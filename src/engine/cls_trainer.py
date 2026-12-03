"""Step-based classifier/probe trainer, frozen latent extractor, and zero-leakage suite runner."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.dataset import ImageNet10Dataset, make_dataloaders, seed_worker
from src.engine.base_trainer import BaseTrainer
from src.engine.factories import build_optimizer, build_scheduler, measure_inference_time
from src.engine.tracker import RunTracker
from src.losses import build_loss
from src.models.autoencoder import count_parameters
from src.models.registry import build_model
from src.utils.checkpoint import (
    append_trial_row,
    atomic_write_file,
    load_checkpoint,
    load_completed_trial_ids,
    mark_run_done,
    register_checkpoint,
    sha256_file,
    update_peak_gpu_bytes,
)
from src.utils.metrics import evaluate_classification_metrics, summarize_repeats
from src.utils.seed import set_seed

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def _save_cls_curves_png(history: list[dict[str, Any]], out_path: Path, title: str) -> Path | None:
    """Save Train/Val loss and Val Top-1/Macro-F1 curves versus global step."""
    if plt is None or not history:
        return None
    steps = [int(h["global_step"]) for h in history]
    tr_loss = [float(h["train_loss"]) for h in history]
    va_loss = [float(h["val_loss"]) for h in history]
    va_acc = [float(h["val_top1_acc"]) for h in history]
    va_f1 = [float(h["val_macro_f1"]) for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(steps, tr_loss, label="Train Loss", marker="o", markersize=3)
    axes[0].plot(steps, va_loss, label="VAL Loss", marker="s", markersize=3)
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Global Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(steps, va_acc, label="VAL Top-1 Acc", marker="o", markersize=3)
    axes[1].plot(steps, va_f1, label="VAL Macro-F1", marker="s", markersize=3)
    axes[1].set_title(f"{title} — VAL Accuracy & Macro-F1")
    axes[1].set_xlabel("Global Step")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    atomic_write_file(out_path, lambda tmp: fig.savefig(tmp, dpi=150, format="png"))
    plt.close(fig)
    return out_path


def _save_trials_comparison_png(
    trial_summaries: list[dict[str, Any]],
    out_path: Path,
    suite_id: str,
) -> Path | None:
    """Save a bar chart comparing all 100%-label hyperparameter trials on VAL metrics."""
    if plt is None or not trial_summaries:
        return None
    labels = []
    f1s = []
    accs = []
    for s in trial_summaries:
        tcfg = s.get("trial_cfg", {})
        tid = str(tcfg.get("trial_id", s.get("run_id", "?")))
        stem = tcfg.get("stem_mode")
        labels.append(f"{tid}\n({stem})" if stem else tid)
        f1s.append(float(s["val_macro_f1"]))
        accs.append(float(s["val_top1_acc"]))

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(8.0, len(labels) * 1.15), 4.5))
    ax.bar(x - width / 2, accs, width, label="VAL Top-1 Acc")
    ax.bar(x + width / 2, f1s, width, label="VAL Macro-F1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"{suite_id} — 100%-Label Trial Comparison (VAL)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    for i, (a, f) in enumerate(zip(accs, f1s)):
        ax.text(i - width / 2, a + 0.01, f"{a:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + width / 2, f + 0.01, f"{f:.3f}", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    atomic_write_file(out_path, lambda tmp: fig.savefig(tmp, dpi=150, format="png"))
    plt.close(fig)
    return out_path


def _encode_split(
    ae_model: torch.nn.Module,
    npz_data: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode un-augmented images once using ``ae_model.extract_features(x)``."""
    ds = ImageNet10Dataset(npz_data["images"], npz_data["labels"], indices, transform=None)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    feats: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            z = ae_model.extract_features(x_batch.to(device))
            feats.append(z.detach().cpu().numpy().astype(np.float32))
            labels.append(y_batch.numpy().astype(np.int64))

    return np.concatenate(feats, axis=0), np.concatenate(labels, axis=0)


def extract_and_cache_latents(
    npz_data: dict[str, np.ndarray],
    ae_checkpoint_path: str | Path,
    output_npz_path: str | Path,
    batch_size: int = 256,
    num_workers: int = 0,
    device: torch.device | None = None,
) -> Path:
    """Freeze an AE/VAE checkpoint, encode un-augmented splits once, and cache to disk."""
    out_path = Path(output_npz_path)
    if out_path.exists():
        return out_path

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(ae_checkpoint_path)
    extra = ckpt.get("extra", {})
    model_cfg = extra.get("model_config")
    if not model_cfg:
        raise KeyError(
            f"Checkpoint {ae_checkpoint_path} missing 'extra.model_config' required to rebuild AE."
        )

    ae = build_model(model_cfg).to(dev)
    ae.load_state_dict(ckpt["model_state_dict"])
    ae.eval()
    for p in ae.parameters():
        p.requires_grad = False

    z_tr, y_tr = _encode_split(ae, npz_data, npz_data["train_idx"], dev, batch_size, num_workers)
    z_tr10, y_tr10 = _encode_split(
        ae, npz_data, npz_data["train_10pct_idx"], dev, batch_size, num_workers
    )
    z_va, y_va = _encode_split(ae, npz_data, npz_data["val_idx"], dev, batch_size, num_workers)
    z_te, y_te = _encode_split(ae, npz_data, npz_data["test_idx"], dev, batch_size, num_workers)
    latent_dim = int(z_tr.shape[1])

    def _save(tmp_path: Path) -> None:
        with tmp_path.open("wb") as f:
            np.savez_compressed(
                f,
                latent_dim=np.array([latent_dim], dtype=np.int64),
                z_train=z_tr,
                y_train=y_tr,
                z_train_10pct=z_tr10,
                y_train_10pct=y_tr10,
                z_val=z_va,
                y_val=y_va,
                z_test=z_te,
                y_test=y_te,
            )

    atomic_write_file(out_path, _save)
    return out_path


def standardize_latents_train_only(
    z_train: np.ndarray,
    z_val: np.ndarray,
    z_test: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[float], list[float]]:
    """Standardize frozen latent vectors using TRAIN mean/std ONLY (zero VAL/TEST leakage)."""
    mean = z_train.mean(axis=0, keepdims=True)
    std = z_train.std(axis=0, keepdims=True) + 1e-6

    z_tr_norm = ((z_train - mean) / std).astype(np.float32)
    z_va_norm = ((z_val - mean) / std).astype(np.float32)
    z_te_norm = ((z_test - mean) / std).astype(np.float32) if z_test is not None else None

    return (
        z_tr_norm,
        z_va_norm,
        z_te_norm,
        [float(v) for v in mean.squeeze(0)],
        [float(v) for v in std.squeeze(0)],
    )


class ClsTrainer(BaseTrainer):
    """Step-based trainer for frozen latent probes and pixel-trained image classifiers."""

    def train_step(self, batch: Any) -> dict[str, torch.Tensor]:
        xb, yb = batch
        xb = xb.to(self.device, non_blocking=True)
        yb = yb.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model(xb)
        loss_dict = self.loss_fn(logits, yb)
        loss_dict["loss"].backward()
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        return loss_dict

    def evaluate_val(self) -> dict[str, float]:
        """Evaluate strictly on VAL (never touches TEST)."""
        self.model.eval()
        total_loss = 0.0
        total_n = 0
        preds: list[np.ndarray] = []
        targets: list[np.ndarray] = []

        with torch.no_grad():
            for xb, yb in self.loaders["val"]:
                xb = xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)
                logits = self.model(xb)
                loss = self.loss_fn(logits, yb)["loss"]
                total_loss += float(loss.item()) * int(yb.shape[0])
                total_n += int(yb.shape[0])
                preds.append(logits.argmax(dim=1).detach().cpu().numpy())
                targets.append(yb.detach().cpu().numpy())

        y_pred = np.concatenate(preds, axis=0)
        y_true = np.concatenate(targets, axis=0)
        metrics = evaluate_classification_metrics(y_true, y_pred)
        val_loss = total_loss / float(max(1, total_n))
        return {
            "val_loss": float(val_loss),
            "val_top1_acc": float(metrics["top1_acc"]),
            "val_macro_f1": float(metrics["macro_f1"]),
        }

    def fit(
        self,
        stop_after_steps: int | None = None,
        split_regime: str = "100pct",
        register_checkpoint_on_done: bool = True,
    ) -> dict[str, Any]:
        status, state = self._init_or_resume()
        if status == "done":
            return state

        train_cfg = self.cfg.get("train", {})
        protocol_cfg = self.cfg["protocol"]
        max_steps = int(train_cfg.get("max_steps") or protocol_cfg["max_classifier_steps"])
        eval_every_steps = int(
            train_cfg.get("eval_every_steps") or protocol_cfg["eval_every_steps"]
        )
        patience_evals = int(
            train_cfg.get("early_stopping_patience_evals")
            or protocol_cfg["early_stopping_patience_evals"]
        )
        min_delta = float(
            train_cfg.get("early_stopping_min_delta")
            if train_cfg.get("early_stopping_min_delta") is not None
            else protocol_cfg["early_stopping_min_delta"]
        )

        epoch = int(state["epoch"])
        global_step = int(state["global_step"])
        best_val_loss = float(state["best_val"])
        no_improve_evals = int(state["no_improve_evals"])
        history: list[dict[str, Any]] = list(state["history"])
        prev_time_sec = float(state["prev_time_sec"])
        prev_peak_gpu_bytes = int(state["prev_peak_gpu_bytes"])
        eval_idx = len(history)
        run_id = str(self.tracker.run_id)

        session_start = time.perf_counter()
        try:
            stop_requested = False
            while global_step < max_steps and no_improve_evals < patience_evals and not stop_requested:
                epoch += 1
                self.model.train()
                tr_loss_sum = 0.0
                tr_n = 0

                for batch in self.loaders["train"]:
                    if global_step >= max_steps or no_improve_evals >= patience_evals:
                        break
                    xb, yb = batch
                    loss_dict = self.train_step(batch)
                    batch_n = int(yb.shape[0])
                    tr_loss_sum += float(loss_dict["loss"].item()) * batch_n
                    tr_n += batch_n
                    global_step += 1

                    should_stop_here = (
                        stop_after_steps is not None and global_step >= int(stop_after_steps)
                    )
                    should_eval = (
                        global_step % eval_every_steps == 0
                        or global_step >= max_steps
                        or should_stop_here
                    )

                    if should_eval:
                        eval_idx += 1
                        train_loss = tr_loss_sum / float(max(1, tr_n))
                        val_stats = self.evaluate_val()
                        self.model.train()
                        total_time_sec = prev_time_sec + (time.perf_counter() - session_start)

                        is_best = val_stats["val_loss"] < (best_val_loss - min_delta)
                        if is_best:
                            best_val_loss = val_stats["val_loss"]
                            no_improve_evals = 0
                        else:
                            no_improve_evals += 1

                        peak_mb_preview = round(
                            update_peak_gpu_bytes(prev_peak_gpu_bytes) / (1024.0 * 1024.0), 2
                        )
                        history.append(
                            {
                                "eval_idx": eval_idx,
                                "epoch": epoch,
                                "global_step": global_step,
                                "train_loss": round(train_loss, 6),
                                "val_loss": round(val_stats["val_loss"], 6),
                                "val_top1_acc": round(val_stats["val_top1_acc"], 6),
                                "val_macro_f1": round(val_stats["val_macro_f1"], 6),
                                "elapsed_sec": round(total_time_sec, 2),
                                "peak_gpu_mb": peak_mb_preview,
                            }
                        )
                        prev_peak_gpu_bytes = self._save_state(
                            epoch=epoch,
                            global_step=global_step,
                            best_val=best_val_loss,
                            no_improve_evals=no_improve_evals,
                            history=history,
                            total_time_sec=total_time_sec,
                            prev_peak_gpu_bytes=prev_peak_gpu_bytes,
                            is_best=is_best,
                        )
                        star = " *" if is_best else ""
                        print(
                            f"[{run_id}] step {global_step:>4d}/{max_steps} (ep {epoch:>2d}) "
                            f"| tr_loss={train_loss:.4f} | val_loss={val_stats['val_loss']:.4f} "
                            f"| val_acc={val_stats['val_top1_acc']:.4f} "
                            f"| val_f1={val_stats['val_macro_f1']:.4f} "
                            f"| pat={no_improve_evals}/{patience_evals}{star}",
                            flush=True,
                        )
                        tr_loss_sum = 0.0
                        tr_n = 0

                        if should_stop_here:
                            self.tracker.interrupt(
                                total_train_time_sec=round(total_time_sec, 3),
                                peak_gpu_mem_mb=round(
                                    prev_peak_gpu_bytes / (1024.0 * 1024.0), 2
                                ),
                            )
                            return {
                                "status": "interrupted",
                                "run_id": run_id,
                                "epoch": epoch,
                                "global_step": global_step,
                                "best_val_loss": best_val_loss,
                            }

                        if no_improve_evals >= patience_evals or global_step >= max_steps:
                            stop_requested = True
                            break

            best_pt = self._reload_best_weights()
            final_val = self.evaluate_val()
            inf_stats = measure_inference_time(self.model, self.loaders["val"], self.device)
            final_time_sec = prev_time_sec + (time.perf_counter() - session_start)
            final_peak_bytes = update_peak_gpu_bytes(prev_peak_gpu_bytes)
            peak_gpu_mb = round(final_peak_bytes / (1024.0 * 1024.0), 2)

            if register_checkpoint_on_done:
                best_pt_path, best_sha = self._register_best_checkpoint(
                    val_metric_name="val_macro_f1",
                    val_metric_value=final_val["val_macro_f1"],
                    split_regime=split_regime,
                )
            else:
                best_pt_path = str(best_pt) if best_pt is not None else None
                best_sha = sha256_file(best_pt) if best_pt is not None and best_pt.exists() else None

            curves_path = _save_cls_curves_png(history, self.run_dir / "curves.png", title=run_id)
            summary = {
                "run_id": run_id,
                "task": self.cfg["task"],
                "model_type": self.cfg["model"]["type"],
                "input_size": int(getattr(self.model, "input_size", self.cfg["dataset"]["image_size"])),
                "split_regime": split_regime,
                "seed": int(self.cfg.get("seed", self.cfg["splits"]["base_train_seed"])),
                "num_params": int(count_parameters(self.model)),
                "steps_completed": int(global_step),
                "total_train_time_sec": round(final_time_sec, 3),
                "peak_gpu_mem_mb": peak_gpu_mb,
                "inference_ms_per_img": inf_stats["ms_per_image"],
                "val_loss": float(final_val["val_loss"]),
                "val_top1_acc": float(final_val["val_top1_acc"]),
                "val_macro_f1": float(final_val["val_macro_f1"]),
                "val_metrics": final_val,
                "best_checkpoint_path": best_pt_path,
                "best_checkpoint_sha256": best_sha,
                "curves_png": str(curves_path) if curves_path is not None else None,
            }
            mark_run_done(self.run_dir, summary)
            self.tracker.finish(
                total_train_time_sec=round(final_time_sec, 3),
                peak_gpu_mem_mb=peak_gpu_mb,
                inference_ms_per_img=inf_stats["ms_per_image"],
                best_checkpoint_path=best_pt_path,
                best_checkpoint_sha256=best_sha,
                val_metrics=final_val,
                test_metrics=None,
            )
            return summary
        except BaseException as exc:
            self.tracker.fail(exc)
            raise


def _build_probe_loaders(
    latents_npz_path: Path,
    label_mode: str,
    batch_size: int,
    seed: int,
) -> tuple[dict[str, DataLoader], int, dict[str, Any]]:
    with np.load(latents_npz_path) as data:
        latent_dim = int(data["latent_dim"][0])
        if label_mode == "100pct":
            z_tr, y_tr = data["z_train"], data["y_train"]
        elif label_mode == "10pct":
            z_tr, y_tr = data["z_train_10pct"], data["y_train_10pct"]
        else:
            raise ValueError(f"Invalid label_mode: {label_mode!r}")
        z_va, y_va = data["z_val"], data["y_val"]

    x_tr_norm, x_va_norm, _, mean_1d, std_1d = standardize_latents_train_only(z_tr, z_va)
    gen = torch.Generator().manual_seed(int(seed))
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr_norm), torch.from_numpy(y_tr.astype(np.int64))),
        batch_size=int(batch_size),
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=gen,
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_va_norm), torch.from_numpy(y_va.astype(np.int64))),
        batch_size=512,
        shuffle=False,
    )
    extra = {
        "latent_norm_mean": mean_1d,
        "latent_norm_std": std_1d,
        "latents_npz": str(latents_npz_path),
    }
    return {"train": tr_loader, "val": va_loader}, latent_dim, extra


def _prepare_single_cls_run(
    base_cfg: dict[str, Any],
    trial_cfg: dict[str, Any],
    npz_data: dict[str, np.ndarray],
    label_mode: str,
    seed: int,
    latents_npz_path: Path | None,
    ae_checkpoint: str | Path | None,
    device: torch.device,
) -> tuple[dict[str, Any], torch.nn.Module, dict[str, DataLoader], dict[str, Any]]:
    run_cfg = copy.deepcopy(base_cfg)
    run_cfg["seed"] = int(seed)
    model_cfg = dict(run_cfg["model"])
    for key in ("stem_mode", "hidden_dim", "dropout"):
        if key in trial_cfg:
            model_cfg[key] = trial_cfg[key]
    if ae_checkpoint is not None and model_cfg["type"] == "encoder_classifier":
        model_cfg["pretrained_ae_checkpoint"] = str(ae_checkpoint)

    set_seed(seed)
    train_cfg = run_cfg.get("train", {})
    checkpoint_extra: dict[str, Any] = {"trial_cfg": dict(trial_cfg), "label_mode": label_mode}

    if run_cfg["task"] == "probe":
        if latents_npz_path is None:
            raise ValueError("latents_npz_path is required for probe training.")
        loaders, latent_dim, norm_extra = _build_probe_loaders(
            latents_npz_path=latents_npz_path,
            label_mode=label_mode,
            batch_size=int(trial_cfg.get("batch_size", 256)),
            seed=seed,
        )
        model_cfg["latent_dim"] = latent_dim
        checkpoint_extra.update(norm_extra)
        if ae_checkpoint is not None:
            checkpoint_extra["ae_checkpoint"] = str(ae_checkpoint)
    else:
        loaders = make_dataloaders(
            npz_data,
            batch_size=int(trial_cfg.get("batch_size", 128)),
            label_mode=label_mode,
            augment_train=bool(train_cfg.get("augment_train", True)),
            seed=seed,
            num_workers=int(train_cfg.get("num_workers", 2)),
        )

    run_cfg["model"] = model_cfg
    model = build_model(model_cfg).to(device)
    return run_cfg, model, loaders, checkpoint_extra


def _run_one_cls_job(
    base_cfg: dict[str, Any],
    trial_cfg: dict[str, Any],
    npz_data: dict[str, np.ndarray],
    run_id: str,
    run_dir: Path,
    runs_dir: Path,
    checkpoints_csv: Path,
    results_root: Path,
    label_mode: str,
    seed: int,
    latents_npz_path: Path | None,
    ae_checkpoint: str | Path | None,
    member: str | None,
    device: torch.device,
    register_ckpt: bool,
) -> dict[str, Any]:
    run_cfg, model, loaders, ckpt_extra = _prepare_single_cls_run(
        base_cfg=base_cfg,
        trial_cfg=trial_cfg,
        npz_data=npz_data,
        label_mode=label_mode,
        seed=seed,
        latents_npz_path=latents_npz_path,
        ae_checkpoint=ae_checkpoint,
        device=device,
    )
    loss_fn = build_loss(run_cfg.get("loss", {"type": "cross_entropy"}))

    base_lr = float(trial_cfg["lr"])
    lr_scale = float(trial_cfg.get("backbone_lr_scale", 1.0))
    params = (
        model.parameter_groups(base_lr, lr_scale)
        if hasattr(model, "parameter_groups")
        else model.parameters()
    )
    opt_cfg = {
        **run_cfg.get("optimizer", {"type": "adamw"}),
        "lr": base_lr,
        "weight_decay": float(trial_cfg.get("weight_decay", 0.0)),
    }
    optimizer = build_optimizer(params, opt_cfg)
    max_steps = int(run_cfg.get("train", {}).get("max_steps") or run_cfg["protocol"]["max_classifier_steps"])
    scheduler = build_scheduler(optimizer, run_cfg.get("scheduler"), total_steps=max_steps)

    tracker = RunTracker(
        run_id=run_id,
        task=run_cfg["task"],
        config=run_cfg,
        runs_dir=runs_dir,
        member=member,
    )
    trainer = ClsTrainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        loaders=loaders,
        tracker=tracker,
        cfg=run_cfg,
        device=device,
        run_dir=run_dir,
        checkpoints_csv=checkpoints_csv,
        checkpoint_extra=ckpt_extra,
        results_root=results_root,
    )
    summary = trainer.fit(
        split_regime=label_mode,
        register_checkpoint_on_done=register_ckpt,
    )
    summary["trial_cfg"] = dict(trial_cfg)
    return summary


def run_classifier_suite(
    cfg: dict[str, Any],
    npz_data: dict[str, np.ndarray],
    results_root: str | Path,
    ae_checkpoint: str | Path | None = None,
    member: str | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run <=8 100%-label trials (VAL-only, zero TEST leakage), select winner, and run 10% repeats."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res_root = Path(results_root).expanduser().resolve()
    runs_dir = res_root / "runs"
    checkpoints_csv = res_root / "checkpoints.csv"

    suite_id = str(cfg["run_id"])
    suite_dir = res_root / "artifacts" / suite_id
    trials_csv = suite_dir / f"{suite_id}_trials.csv"
    done_trials = load_completed_trial_ids(trials_csv)

    trials = list(cfg.get("trials") or [])
    max_trials = int(cfg["protocol"]["max_trials_per_model"])
    if not (1 <= len(trials) <= max_trials):
        raise ValueError(f"{suite_id} has {len(trials)} trials; must be in [1, {max_trials}].")

    effective_ae_ckpt = ae_checkpoint or cfg["model"].get("pretrained_ae_checkpoint")
    latents_npz_path: Path | None = None
    if cfg["task"] == "probe":
        if not effective_ae_ckpt:
            raise ValueError(
                f"Probe suite '{suite_id}' requires --ae-checkpoint or model.pretrained_ae_checkpoint."
            )
        ckpt_tag = Path(str(effective_ae_ckpt)).parent.name or "ae"
        latents_npz_path = res_root / "cache" / f"{ckpt_tag}_latents.npz"
        extract_and_cache_latents(
            npz_data=npz_data,
            ae_checkpoint_path=effective_ae_ckpt,
            output_npz_path=latents_npz_path,
            num_workers=int(cfg.get("train", {}).get("num_workers", 0)),
            device=dev,
        )

    base_seed = int(cfg.get("seed", cfg["splits"]["base_train_seed"]))
    trial_summaries: list[dict[str, Any]] = []

    for trial_cfg in trials:
        tid = str(trial_cfg["trial_id"])
        trial_run_id = f"{suite_id}_{tid}"
        summary = _run_one_cls_job(
            base_cfg=cfg,
            trial_cfg=trial_cfg,
            npz_data=npz_data,
            run_id=trial_run_id,
            run_dir=suite_dir / "trials_100pct" / tid,
            runs_dir=runs_dir,
            checkpoints_csv=checkpoints_csv,
            results_root=res_root,
            label_mode="100pct",
            seed=base_seed,
            latents_npz_path=latents_npz_path,
            ae_checkpoint=effective_ae_ckpt,
            member=member,
            device=dev,
            register_ckpt=False,
        )
        trial_summaries.append(summary)

        if tid not in done_trials:
            append_trial_row(
                trials_csv,
                {
                    "trial_id": tid,
                    "lr": trial_cfg["lr"],
                    "weight_decay": trial_cfg.get("weight_decay", 0.0),
                    "batch_size": trial_cfg.get("batch_size", 128),
                    "backbone_lr_scale": trial_cfg.get("backbone_lr_scale", 1.0),
                    "hidden_dim": trial_cfg.get("hidden_dim", 0),
                    "dropout": trial_cfg.get("dropout", 0.0),
                    "stem_mode": trial_cfg.get("stem_mode", "n/a"),
                    "val_loss": round(summary["val_loss"], 6),
                    "val_top1_acc": round(summary["val_top1_acc"], 6),
                    "val_macro_f1": round(summary["val_macro_f1"], 6),
                    "train_time_sec": summary["total_train_time_sec"],
                    "num_params": summary["num_params"],
                },
            )
            done_trials.add(tid)

    # Strictly select winner on VAL macro-F1 (tie-break on lowest VAL loss) — zero TEST leakage.
    best_100 = max(trial_summaries, key=lambda r: (r["val_macro_f1"], -r["val_loss"]))
    winning_cfg = best_100["trial_cfg"]

    win_ckpt = best_100.get("best_checkpoint_path")
    if win_ckpt and Path(win_ckpt).exists():
        rel_win = str(Path(win_ckpt).resolve().relative_to(res_root))
        register_checkpoint(
            checkpoints_csv,
            {
                "checkpoint_id": f"{suite_id}_100pct_seed{base_seed}",
                "run_id": best_100["run_id"],
                "model_type": cfg["model"]["type"],
                "split_regime": "100pct",
                "seed": base_seed,
                "drive_rel_path": rel_win,
                "sha256": best_100["best_checkpoint_sha256"] or sha256_file(win_ckpt),
                "val_metric_name": "val_macro_f1",
                "val_metric_value": round(float(best_100["val_macro_f1"]), 6),
            },
        )

    runs_10pct: list[dict[str, Any]] = []
    summary_10pct: dict[str, Any] | None = None
    if bool(cfg.get("train", {}).get("run_10pct_repeats", False)):
        seeds_10pct = [int(s) for s in cfg["splits"]["ten_percent_seeds"]]
        for seed in seeds_10pct:
            rep_run_id = f"{suite_id}_10pct_seed{seed}"
            rep_summary = _run_one_cls_job(
                base_cfg=cfg,
                trial_cfg=winning_cfg,
                npz_data=npz_data,
                run_id=rep_run_id,
                run_dir=suite_dir / "repeats_10pct" / f"seed_{seed}",
                runs_dir=runs_dir,
                checkpoints_csv=checkpoints_csv,
                results_root=res_root,
                label_mode="10pct",
                seed=seed,
                latents_npz_path=latents_npz_path,
                ae_checkpoint=effective_ae_ckpt,
                member=member,
                device=dev,
                register_ckpt=True,
            )
            runs_10pct.append(rep_summary)

        summary_10pct = {
            "val_top1_acc": summarize_repeats([r["val_top1_acc"] for r in runs_10pct]),
            "val_macro_f1": summarize_repeats([r["val_macro_f1"] for r in runs_10pct]),
            "train_time_sec": summarize_repeats([r["total_train_time_sec"] for r in runs_10pct]),
            "num_params": int(best_100["num_params"]),
        }

    trials_chart = _save_trials_comparison_png(
        trial_summaries,
        suite_dir / f"{suite_id}_trials_comparison.png",
        suite_id=suite_id,
    )
    report = {
        "run_id": suite_id,
        "task": cfg["task"],
        "model_type": cfg["model"]["type"],
        "num_trials": len(trial_summaries),
        "best_100pct": best_100,
        "all_trials_100pct": trial_summaries,
        "runs_10pct": runs_10pct,
        "summary_10pct": summary_10pct,
        "trials_comparison_png": str(trials_chart) if trials_chart is not None else None,
    }
    atomic_write_file(
        suite_dir / f"{suite_id}_summary.json",
        lambda tmp: tmp.write_text(json.dumps(report, indent=2), encoding="utf-8"),
    )
    return report
