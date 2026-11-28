# Frozen encoder latent extraction + resumable Linear/MLP probe training & 10%-label repeats.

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
from src.data.dataset import ImageNet10Dataset
from src.models.autoencoder import ConvAutoencoder, count_parameters
from src.models.probes import build_probe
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

# Allow checking trial lists and syntax locally without PyTorch installed.
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None

# At most 8 hyperparameter trials per model (enforced against MAX_TRIALS_PER_MODEL).
LINEAR_PROBE_TRIALS = [
    {"trial_id": "lin_t01", "lr": 1e-1, "weight_decay": 0.0,  "batch_size": 256},
    {"trial_id": "lin_t02", "lr": 3e-2, "weight_decay": 1e-4, "batch_size": 256},
    {"trial_id": "lin_t03", "lr": 1e-2, "weight_decay": 0.0,  "batch_size": 256},
    {"trial_id": "lin_t04", "lr": 1e-2, "weight_decay": 1e-3, "batch_size": 256},
    {"trial_id": "lin_t05", "lr": 3e-3, "weight_decay": 1e-4, "batch_size": 128},
    {"trial_id": "lin_t06", "lr": 1e-3, "weight_decay": 1e-2, "batch_size": 128},
]

MLP_PROBE_TRIALS = [
    {"trial_id": "mlp_t01", "lr": 1e-2, "weight_decay": 1e-4, "hidden_dim": 128, "dropout": 0.1, "batch_size": 256},
    {"trial_id": "mlp_t02", "lr": 3e-3, "weight_decay": 1e-4, "hidden_dim": 128, "dropout": 0.2, "batch_size": 256},
    {"trial_id": "mlp_t03", "lr": 3e-3, "weight_decay": 1e-3, "hidden_dim": 256, "dropout": 0.2, "batch_size": 256},
    {"trial_id": "mlp_t04", "lr": 1e-3, "weight_decay": 1e-4, "hidden_dim": 256, "dropout": 0.2, "batch_size": 256},
    {"trial_id": "mlp_t05", "lr": 1e-3, "weight_decay": 1e-3, "hidden_dim": 256, "dropout": 0.3, "batch_size": 128},
    {"trial_id": "mlp_t06", "lr": 1e-3, "weight_decay": 1e-4, "hidden_dim": 512, "dropout": 0.3, "batch_size": 256},
    {"trial_id": "mlp_t07", "lr": 5e-4, "weight_decay": 1e-3, "hidden_dim": 512, "dropout": 0.4, "batch_size": 128},
    {"trial_id": "mlp_t08", "lr": 3e-4, "weight_decay": 1e-4, "hidden_dim": 256, "dropout": 0.2, "batch_size": 128},
]

assert len(LINEAR_PROBE_TRIALS) <= MAX_TRIALS_PER_MODEL
assert len(MLP_PROBE_TRIALS) <= MAX_TRIALS_PER_MODEL


def _require_torch():
    if torch is None or nn is None:
        raise ImportError("PyTorch is required to extract latents or train probes.")


def _encode_split(encoder, npz_data, indices, device, batch_size=256, num_workers=2):
    """Run the frozen encoder once over UN-AUGMENTED images in indices."""
    ds = ImageNet10Dataset(npz_data["images"], npz_data["labels"], indices, transform=None)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    feats = []
    labels = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            z = encoder(x_batch.to(device))
            feats.append(z.cpu().numpy().astype(np.float32))
            labels.append(y_batch.numpy().astype(np.int64))

    return np.concatenate(feats, axis=0), np.concatenate(labels, axis=0)


def extract_and_save_latents(
    npz_data,
    ae_best_pt,
    latent_dim,
    output_npz_path,
    batch_size=256,
    num_workers=2,
):
    """Freeze winning Part A encoder, encode un-augmented splits once, and save to disk."""
    _require_torch()
    out_path = Path(output_npz_path)
    if out_path.exists():
        print(f"[latents] Found existing cached latents: {out_path}. Skipping extraction.")
        return out_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ae = ConvAutoencoder(latent_dim=int(latent_dim))
    ckpt = load_checkpoint(ae_best_pt)
    ae.load_state_dict(ckpt["model_state_dict"])

    # Freeze encoder weights permanently and switch BatchNorm to eval mode.
    encoder = ae.encoder.to(device)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    z_train, y_train = _encode_split(encoder, npz_data, npz_data["train_idx"], device, batch_size, num_workers)
    z_train_10pct, y_train_10pct = _encode_split(
        encoder, npz_data, npz_data["train_10pct_idx"], device, batch_size, num_workers
    )
    z_val, y_val = _encode_split(encoder, npz_data, npz_data["val_idx"], device, batch_size, num_workers)
    z_test, y_test = _encode_split(encoder, npz_data, npz_data["test_idx"], device, batch_size, num_workers)

    def _save(tmp_path):
        with tmp_path.open("wb") as f:
            np.savez_compressed(
                f,
                latent_dim=np.array([int(latent_dim)], dtype=np.int64),
                z_train=z_train,
                y_train=y_train,
                z_train_10pct=z_train_10pct,
                y_train_10pct=y_train_10pct,
                z_val=z_val,
                y_val=y_val,
                z_test=z_test,
                y_test=y_test,
            )

    atomic_write_file(out_path, _save)
    print(f"[latents] Saved frozen features -> {out_path} (z_train={z_train.shape})")
    return out_path


def _load_latents(latents_path):
    with np.load(Path(latents_path)) as data:
        return {k: data[k] for k in data.files}


def _evaluate_probe(model, loader, criterion, device):
    """Return loss, Top-1 accuracy, macro-F1, and confusion matrix on a latent split."""
    model.eval()
    total_loss = 0.0
    total_n = 0
    preds = []
    targets = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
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


def train_single_probe(
    latents_data,
    run_dir,
    run_name,
    model_type,
    trial_cfg,
    label_mode="100pct",
    seed=BASE_TRAIN_SEED,
    max_steps=MAX_CLASSIFIER_STEPS,
):
    """Train or resume one frozen-latent probe run with shared step cap and early stopping."""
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

    if label_mode == "100pct":
        x_tr, y_tr = latents_data["z_train"], latents_data["y_train"]
    elif label_mode == "10pct":
        x_tr, y_tr = latents_data["z_train_10pct"], latents_data["y_train_10pct"]
    else:
        raise ValueError(f"Invalid label_mode: {label_mode!r}")

    # Standardize latent features using TRAIN statistics ONLY (zero VAL/TEST leakage).
    mean = x_tr.mean(axis=0, keepdims=True)
    std = x_tr.std(axis=0, keepdims=True) + 1e-6
    x_tr_norm = ((x_tr - mean) / std).astype(np.float32)
    x_va_norm = ((latents_data["z_val"] - mean) / std).astype(np.float32)
    x_te_norm = ((latents_data["z_test"] - mean) / std).astype(np.float32)

    batch_size = int(trial_cfg["batch_size"])
    gen = torch.Generator().manual_seed(int(seed))
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr_norm), torch.from_numpy(y_tr.astype(np.int64))),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_va_norm), torch.from_numpy(latents_data["y_val"].astype(np.int64))),
        batch_size=512,
        shuffle=False,
    )
    te_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_te_norm), torch.from_numpy(latents_data["y_test"].astype(np.int64))),
        batch_size=512,
        shuffle=False,
    )

    latent_dim = int(latents_data["latent_dim"][0])
    model = build_probe(
        model_type=model_type,
        latent_dim=latent_dim,
        hidden_dim=trial_cfg.get("hidden_dim", 256),
        dropout=trial_cfg.get("dropout", 0.2),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(trial_cfg["lr"]),
        weight_decay=float(trial_cfg["weight_decay"]),
    )
    criterion = nn.CrossEntropyLoss()

    steps_per_epoch = max(1, len(tr_loader))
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
        print(f"[{run_name}] Resuming at epoch {start_epoch}/{max_epochs} (step {global_step}/{max_steps})")

    session_start = time.perf_counter()

    for epoch in range(start_epoch, max_epochs + 1):
        if global_step >= max_steps:
            break
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0

        for xb, yb in tr_loader:
            if global_step >= max_steps:
                break
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            tr_loss_sum += float(loss.item()) * len(yb)
            tr_n += len(yb)
            global_step += 1

        train_loss = tr_loss_sum / float(max(1, tr_n))
        val_stats = _evaluate_probe(model, va_loader, criterion, device)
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
            }
        )

        # Also save best.pt on epoch 1 if best_val_loss was still inf before epoch 1.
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

        if no_improve_epochs >= EARLY_STOPPING_PATIENCE or global_step >= max_steps:
            break

    # Final evaluation strictly reloads best.pt (selected on VAL loss).
    best_pt = get_run_paths(run_path)["best_pt"]
    if best_pt.exists():
        model.load_state_dict(load_checkpoint(best_pt)["model_state_dict"])

    val_final = _evaluate_probe(model, va_loader, criterion, device)
    test_final = _evaluate_probe(model, te_loader, criterion, device)
    final_time = prev_time_sec + (time.perf_counter() - session_start)
    final_gpu = update_peak_gpu_bytes(prev_peak_gpu)

    summary = {
        "run_name": run_name,
        "model_type": model_type,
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


def run_probe_suite(latents_path, results_root, model_type):
    """Run <=8 100%-label trials, pick best on VAL, then repeat 3 seeds on 10% labels."""
    _require_torch()
    if model_type == "linear":
        trials = LINEAR_PROBE_TRIALS
    elif model_type == "mlp":
        trials = MLP_PROBE_TRIALS
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")

    assert len(trials) <= MAX_TRIALS_PER_MODEL
    latents_data = _load_latents(latents_path)
    suite_dir = Path(results_root) / f"probe_{model_type}"
    trials_csv = suite_dir / f"{model_type}_trials.csv"
    done_trials = load_completed_trial_ids(trials_csv)

    # 1. Hyperparameter search on 100% labels (at most 8 trials, resumable via trials CSV).
    trial_summaries = []
    for cfg in trials:
        tid = cfg["trial_id"]
        run_dir = suite_dir / "trials_100pct" / tid
        summary = train_single_probe(
            latents_data=latents_data,
            run_dir=run_dir,
            run_name=f"{model_type}_{tid}",
            model_type=model_type,
            trial_cfg=cfg,
            label_mode="100pct",
            seed=BASE_TRAIN_SEED,
        )
        trial_summaries.append(summary)
        if tid not in done_trials:
            append_trial_row(
                trials_csv,
                {
                    "trial_id": tid,
                    "lr": cfg["lr"],
                    "weight_decay": cfg["weight_decay"],
                    "batch_size": cfg["batch_size"],
                    "hidden_dim": cfg.get("hidden_dim", 0),
                    "dropout": cfg.get("dropout", 0.0),
                    "val_loss": round(summary["val_loss"], 6),
                    "val_top1_acc": round(summary["val_top1_acc"], 6),
                    "val_macro_f1": round(summary["val_macro_f1"], 6),
                    "test_top1_acc": round(summary["test_top1_acc"], 6),
                    "test_macro_f1": round(summary["test_macro_f1"], 6),
                    "train_time_sec": summary["total_train_time_sec"],
                },
            )
            done_trials.add(tid)

    # 2. Pick winning trial strictly on VAL (never TEST!).
    best_100 = max(trial_summaries, key=lambda r: (r["val_top1_acc"], -r["val_loss"]))
    winning_cfg = best_100["trial_cfg"]
    print(f"[{model_type}] Winning 100% trial on VAL: {winning_cfg['trial_id']} (val_acc={best_100['val_top1_acc']:.4f})")

    # 3. Keep winning hyperparameters UNCHANGED and run 3 training seeds on fixed 10% subset.
    runs_10pct = []
    for seed in TEN_PERCENT_SEEDS:
        run_dir = suite_dir / "repeats_10pct" / f"seed_{seed}"
        res = train_single_probe(
            latents_data=latents_data,
            run_dir=run_dir,
            run_name=f"{model_type}_10pct_seed{seed}",
            model_type=model_type,
            trial_cfg=winning_cfg,
            label_mode="10pct",
            seed=seed,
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
        "model_type": model_type,
        "num_trials": len(trial_summaries),
        "best_100pct": best_100,
        "all_trials_100pct": trial_summaries,
        "runs_10pct": runs_10pct,
        "summary_10pct": summary_10pct,
    }
    atomic_write_file(
        suite_dir / f"{model_type}_summary.json",
        lambda tmp: tmp.write_text(json.dumps(report, indent=2), encoding="ascii"),
    )
    return report
