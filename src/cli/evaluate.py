"""Single CLI entry point to verify and evaluate any saved checkpoint on VAL or TEST."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.dataset import ImageNet10Dataset, ensure_local_npz, load_npz_dataset
from src.engine.ae_trainer import _extract_latents_from_outputs
from src.engine.cls_trainer import _encode_split
from src.engine.factories import measure_inference_time
from src.models.autoencoder import BaseAutoencoder, count_parameters
from src.models.probes import LinearProbe, MLPProbe
from src.models.registry import build_model
from src.utils.checkpoint import (
    atomic_write_file,
    load_checkpoint,
    lookup_checkpoint,
    sha256_file,
    verify_checkpoint_sha256,
)
from src.utils.config import get_paths, load_base_config, load_config
from src.utils.metrics import (
    evaluate_classification_metrics,
    format_confusion_matrix_ascii,
    plt,
    save_confusion_matrix_png,
)


def _resolve_checkpoint_ref(
    checkpoint_ref: str,
    results_root: Path,
    verify_sha256: bool,
) -> tuple[Path, str | None, str]:
    """Resolve a path or ``checkpoint_id`` from ``results/checkpoints.csv`` and check SHA-256."""
    checkpoints_csv = results_root / "checkpoints.csv"
    candidate = Path(checkpoint_ref).expanduser()
    csv_row: dict[str, str] | None = None

    if candidate.exists():
        ckpt_path = candidate.resolve()
        ckpt_id = ckpt_path.stem
    else:
        csv_row = lookup_checkpoint(checkpoints_csv, checkpoint_ref)
        if csv_row is None:
            raise FileNotFoundError(
                f"Checkpoint '{checkpoint_ref}' not found as file or checkpoint_id in {checkpoints_csv}."
            )
        rel_or_abs = Path(csv_row["drive_rel_path"])
        ckpt_path = rel_or_abs if rel_or_abs.is_absolute() else (results_root / rel_or_abs)
        ckpt_path = ckpt_path.resolve()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Registered checkpoint file missing: {ckpt_path}")
        ckpt_id = csv_row["checkpoint_id"]

    live_sha = sha256_file(ckpt_path)
    if verify_sha256:
        if csv_row is None and checkpoints_csv.exists():
            # Match by SHA-256 or path if caller passed a direct file path.
            import csv as _csv

            with checkpoints_csv.open("r", encoding="utf-8", newline="") as f:
                for row in _csv.DictReader(f):
                    row_path = Path(row["drive_rel_path"])
                    resolved_row = row_path if row_path.is_absolute() else (results_root / row_path)
                    if resolved_row.resolve() == ckpt_path:
                        csv_row = row
                        ckpt_id = row["checkpoint_id"]
                        break
        if csv_row is None or not csv_row.get("sha256"):
            raise ValueError(
                f"--verify-sha256 requested, but '{checkpoint_ref}' has no entry in {checkpoints_csv}."
            )
        if not verify_checkpoint_sha256(ckpt_path, csv_row["sha256"]):
            raise ValueError(
                f"SHA-256 mismatch for {ckpt_path}: expected {csv_row['sha256']}, got {live_sha}."
            )

    return ckpt_path, live_sha, ckpt_id


def _load_probe_split_tensor(
    split: str,
    npz_data: dict[str, np.ndarray],
    extra: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    latents_npz = extra.get("latents_npz")
    if latents_npz and Path(latents_npz).exists():
        with np.load(latents_npz) as data:
            z_raw = data[f"z_{split}"]
            y_raw = data[f"y_{split}"]
    else:
        ae_ckpt_path = extra.get("ae_checkpoint")
        if not ae_ckpt_path:
            raise KeyError("Probe checkpoint missing both 'latents_npz' and 'ae_checkpoint'.")
        ae_ckpt = load_checkpoint(ae_ckpt_path)
        ae_cfg = dict(ae_ckpt["extra"]["model_config"])
        ae = build_model(ae_cfg).to(device)
        ae.load_state_dict(ae_ckpt["model_state_dict"])
        ae.eval()
        z_raw, y_raw = _encode_split(ae, npz_data, npz_data[f"{split}_idx"], device, num_workers=0)

    mean = np.asarray(extra["latent_norm_mean"], dtype=np.float32)[None, :]
    std = np.asarray(extra["latent_norm_std"], dtype=np.float32)[None, :]
    z_norm = ((z_raw - mean) / std).astype(np.float32)
    return z_norm, y_raw.astype(np.int64)


def evaluate_checkpoint(
    checkpoint: str,
    split: str,
    config_path: str | None = None,
    data_root: str | Path | None = None,
    results_root: str | Path | None = None,
    verify_sha256: bool = False,
    save_cm: bool = False,
    update_run_record: bool = False,
    npz_data: dict[str, np.ndarray] | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Verify and evaluate any saved checkpoint on ``val`` or ``test``."""
    paths = get_paths(data_root)
    res_root = Path(results_root).expanduser().resolve() if results_root else paths["results_dir"]
    base_cfg = load_config(config_path) if config_path else load_base_config()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path, live_sha, ckpt_id = _resolve_checkpoint_ref(checkpoint, res_root, verify_sha256)
    ckpt = load_checkpoint(ckpt_path)
    extra = ckpt.get("extra", {})
    model_cfg = dict(extra.get("model_config") or base_cfg.get("model") or {})
    if not model_cfg:
        raise KeyError(f"Checkpoint {ckpt_path} lacks 'extra.model_config' and no --config supplied.")
    if model_cfg.get("type") == "resnet18":
        model_cfg["pretrained"] = False

    model = build_model(model_cfg).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if npz_data is None:
        local_npz = ensure_local_npz(paths["npz_path"])
        npz_data = load_npz_dataset(local_npz)

    split_key = f"{split}_idx"
    if isinstance(model, (LinearProbe, MLPProbe)):
        z_norm, y_arr = _load_probe_split_tensor(split, npz_data, extra, dev)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(z_norm), torch.from_numpy(y_arr)),
            batch_size=512,
            shuffle=False,
        )
    else:
        ds = ImageNet10Dataset(npz_data["images"], npz_data["labels"], npz_data[split_key], transform=None)
        loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)

    metrics: dict[str, Any]
    if isinstance(model, BaseAutoencoder):
        mse_sum = nn.MSELoss(reduction="sum")
        total_se = 0.0
        total_elems = 0
        latents: list[np.ndarray] = []
        with torch.no_grad():
            for xb, _ in loader:
                xb = xb.to(dev)
                out = model(xb)
                total_se += float(mse_sum(out["x_recon"], xb).item())
                total_elems += int(xb.numel())
                latents.append(
                    _extract_latents_from_outputs(model, out, xb).detach().cpu().numpy()
                )
        mse = total_se / float(max(1, total_elems))
        z_all = np.concatenate(latents, axis=0)
        threshold = float(base_cfg["protocol"]["active_unit_var_threshold"])
        active_units = int(np.sum(np.var(z_all, axis=0) > threshold))
        latent_dim = int(z_all.shape[1])
        inf_stats = measure_inference_time(model, loader, dev)
        metrics = {
            f"{split}_mse": float(mse),
            "mse": float(mse),
            "active_units": active_units,
            "latent_dim": latent_dim,
            "active_unit_ratio": float(active_units / max(1, latent_dim)),
            "inference_ms_per_img": inf_stats["ms_per_image"],
        }
    else:
        ce = nn.CrossEntropyLoss(reduction="sum")
        total_loss = 0.0
        total_n = 0
        preds: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(dev)
                yb = yb.to(dev)
                logits = model(xb)
                total_loss += float(ce(logits, yb).item())
                total_n += int(yb.shape[0])
                preds.append(logits.argmax(dim=1).detach().cpu().numpy())
                targets.append(yb.detach().cpu().numpy())

        y_pred = np.concatenate(preds, axis=0)
        y_true = np.concatenate(targets, axis=0)
        clf_metrics = evaluate_classification_metrics(y_true, y_pred)
        inf_stats = measure_inference_time(model, loader, dev)
        metrics = {
            f"{split}_loss": float(total_loss / float(max(1, total_n))),
            f"{split}_top1_acc": float(clf_metrics["top1_acc"]),
            f"{split}_macro_f1": float(clf_metrics["macro_f1"]),
            "loss": float(total_loss / float(max(1, total_n))),
            "top1_acc": float(clf_metrics["top1_acc"]),
            "macro_f1": float(clf_metrics["macro_f1"]),
            "confusion_matrix": clf_metrics["confusion_matrix"],
            "inference_ms_per_img": inf_stats["ms_per_image"],
        }

        if save_cm:
            fig_dir = res_root / "figures"
            cm_arr = np.asarray(clf_metrics["confusion_matrix"], dtype=np.int64)
            cm_txt_path = fig_dir / f"{ckpt_id}_{split}_cm.txt"
            atomic_write_file(
                cm_txt_path,
                lambda tmp: tmp.write_text(format_confusion_matrix_ascii(cm_arr) + "\n", encoding="utf-8"),
            )
            metrics["cm_txt"] = str(cm_txt_path)
            if plt is not None:
                cm_png = save_confusion_matrix_png(
                    cm_arr,
                    fig_dir / f"{ckpt_id}_{split}_cm.png",
                    title=f"{ckpt_id} ({split.upper()} Confusion Matrix)",
                )
                metrics["cm_png"] = str(cm_png)

    run_id = extra.get("run_id")
    if update_run_record and run_id:
        run_json = res_root / "runs" / f"{run_id}.json"
        if run_json.exists():
            record = json.loads(run_json.read_text(encoding="utf-8"))
            record[f"{split}_metrics"] = metrics
            record["updated_utc"] = datetime.now(timezone.utc).isoformat()
            atomic_write_file(
                run_json,
                lambda tmp: tmp.write_text(json.dumps(record, indent=2), encoding="utf-8"),
            )

    return {
        "checkpoint_id": ckpt_id,
        "checkpoint_path": str(ckpt_path),
        "sha256": live_sha,
        "sha256_verified": bool(verify_sha256),
        "split": split,
        "model_type": model_cfg["type"],
        "num_params": int(count_parameters(model)),
        "metrics": metrics,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint (or checkpoint_id from results/checkpoints.csv) on VAL or TEST."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to .pt checkpoint file or checkpoint_id in results/checkpoints.csv.",
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=["val", "test"],
        help="Dataset split to evaluate.",
    )
    parser.add_argument("--config", default=None, help="Optional YAML config override.")
    parser.add_argument("--data-root", default=None, help="Optional project root containing data/.")
    parser.add_argument("--results-root", default=None, help="Optional results/ directory.")
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="Verify checkpoint SHA-256 against results/checkpoints.csv before evaluation.",
    )
    parser.add_argument(
        "--save-cm",
        action="store_true",
        help="Save confusion matrix artifacts for classifier evaluations.",
    )
    parser.add_argument(
        "--update-run-record",
        action="store_true",
        help="Update results/runs/<run_id>.json with the evaluated split metrics.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    result = evaluate_checkpoint(
        checkpoint=args.checkpoint,
        split=args.split,
        config_path=args.config,
        data_root=args.data_root,
        results_root=args.results_root,
        verify_sha256=args.verify_sha256,
        save_cm=args.save_cm,
        update_run_record=args.update_run_record,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
