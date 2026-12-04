"""Model-agnostic checkpoint verification and VAL/TEST evaluation."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from madgan.core.config import get_paths
from madgan.core.io import atomic_write_file, sha256_file
from madgan.data.datamodule import ImageNet10DataModule
from madgan.data.dataset import ensure_local_npz
from madgan.data.latents import LatentDataModule
from madgan.engine.checkpoint import (
    load_checkpoint,
    lookup_checkpoint,
    verify_checkpoint_sha256,
)
from madgan.engine.trainer import Trainer, resolve_device
from madgan.experiments.runner import _resolve_results_root
from madgan.experiments.study import encode_image_split
from madgan.metrics.classification import (
    format_confusion_matrix_ascii,
    plt,
    save_confusion_matrix_png,
)
from madgan.models.base import MadGanModule


def _resolve_checkpoint_ref(
    checkpoint_ref: str | Path,
    results_root: Path,
    verify_sha256: bool,
) -> tuple[Path, str, str, dict[str, str] | None]:
    """Resolve a file path or ``checkpoint_id`` in ``checkpoints.csv`` and check SHA-256."""
    checkpoints_csv = results_root / "checkpoints.csv"
    candidate = Path(str(checkpoint_ref)).expanduser()
    csv_row: dict[str, str] | None = None

    if candidate.exists():
        ckpt_path = candidate.resolve()
        ckpt_id = ckpt_path.stem
    else:
        csv_row = lookup_checkpoint(checkpoints_csv, str(checkpoint_ref))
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
            with checkpoints_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    row_path = Path(row["drive_rel_path"])
                    resolved_row = (
                        row_path if row_path.is_absolute() else (results_root / row_path)
                    )
                    if resolved_row.resolve() == ckpt_path:
                        csv_row = row
                        ckpt_id = row["checkpoint_id"]
                        break
        if csv_row is None or not csv_row.get("sha256"):
            raise ValueError(
                f"verify_sha256 requested, but '{checkpoint_ref}' has no entry in {checkpoints_csv}."
            )
        if not verify_checkpoint_sha256(ckpt_path, csv_row["sha256"]):
            raise ValueError(
                f"SHA-256 mismatch for {ckpt_path}: expected {csv_row['sha256']}, got {live_sha}."
            )

    return ckpt_path, live_sha, ckpt_id, csv_row


def _resolve_raw_npz(
    *,
    data: Any = None,
    data_root: str | Path | None = None,
) -> ImageNet10DataModule:
    if hasattr(data, "npz_data"):
        return data
    if data is not None:
        try:
            if "images" in data and "labels" in data:
                return ImageNet10DataModule(data, batch_size=128, num_workers=0, cache=False).setup()
        except TypeError:
            pass
    paths = get_paths(data_root)
    local_npz = ensure_local_npz(paths["npz_path"])
    return ImageNet10DataModule(local_npz, batch_size=128, num_workers=0, cache=True).setup()


def resolve_eval_datamodule(
    model: Any,
    extra: dict[str, Any],
    *,
    split: str = "val",
    data: Any = None,
    data_root: str | Path | None = None,
    results_root: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> Any:
    """Resolve the VAL/TEST DataModule from ``model.input_modality`` (zero ``isinstance``)."""
    del results_root
    modality = str(getattr(model, "input_modality", "image")).lower()
    if modality != "latent":
        if hasattr(data, "val_loader") and hasattr(data, "test_loader"):
            return data
        return _resolve_raw_npz(data=data, data_root=data_root)

    if hasattr(data, "scaler") and hasattr(data, "val_loader"):
        return data

    latents_npz = extra.get("latents_npz")
    raw_latents: dict[str, np.ndarray] | None = None
    if latents_npz and Path(latents_npz).exists():
        with np.load(latents_npz) as arc:
            raw_latents = {k: arc[k] for k in arc.files}
    else:
        ae_ckpt_path = extra.get("ae_checkpoint")
        if not ae_ckpt_path:
            raise KeyError(
                "Latent-modality checkpoint has neither an existing 'latents_npz' nor 'ae_checkpoint'."
            )
        img_dm = _resolve_raw_npz(data=data, data_root=data_root)
        npz_data = img_dm.npz_data
        dev = resolve_device(device)
        ae = MadGanModule.load_checkpoint(ae_ckpt_path, map_location="cpu").to(dev)
        ae.eval()
        idx_key = f"{split}_idx"
        z_split, y_split = encode_image_split(ae, npz_data, npz_data[idx_key], dev)
        raw_latents = {
            f"z_{split}": z_split,
            f"y_{split}": y_split,
        }
        if split != "train":
            raw_latents["z_train"] = z_split[:1]
            raw_latents["y_train"] = y_split[:1]

    self_contained = hasattr(model, "mean") and hasattr(model, "std")
    if not self_contained:
        mean_arr = extra.get("latent_norm_mean")
        std_arr = extra.get("latent_norm_std")
        if mean_arr is not None and std_arr is not None:
            mean = np.asarray(mean_arr, dtype=np.float32)[None, :]
            std = np.asarray(std_arr, dtype=np.float32)[None, :]
            for sk in ("train", "train_10pct", "val", "test"):
                zk = f"z_{sk}"
                if zk in raw_latents:
                    raw_latents[zk] = ((raw_latents[zk] - mean) / std).astype(np.float32)

    return LatentDataModule(raw_latents, standardize=False)


def evaluate_checkpoint(
    checkpoint: str | Path,
    split: str = "val",
    *,
    verify_sha256: bool = False,
    save_cm: bool = False,
    update_run_record: bool = False,
    data_root: str | Path | None = None,
    results_root: str | Path | None = None,
    device: str | torch.device = "auto",
    data: Any = None,
) -> dict[str, Any]:
    """Verify and evaluate any registered checkpoint on ``val`` or ``test`` (model-agnostic)."""
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")

    res_root = _resolve_results_root(results_root=results_root, data_root=data_root)
    dev = resolve_device(device)

    ckpt_path, live_sha, ckpt_id, csv_row = _resolve_checkpoint_ref(
        checkpoint, res_root, verify_sha256
    )
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    extra = ckpt.get("extra", {}) or {}

    model = MadGanModule.load_checkpoint(ckpt_path, map_location="cpu")
    model.to(dev)
    model.eval()

    dm = resolve_eval_datamodule(
        model,
        extra,
        split=split,
        data=data,
        data_root=data_root,
        results_root=res_root,
        device=dev,
    )
    trainer = Trainer(device=dev)
    metrics = trainer.evaluate(model, dm, split=split, allow_test=(split == "test"))

    if save_cm and "confusion_matrix" in metrics:
        fig_dir = res_root / "figures"
        cm_arr = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
        cm_txt_path = fig_dir / f"{ckpt_id}_{split}_cm.txt"
        atomic_write_file(
            cm_txt_path,
            lambda tmp: tmp.write_text(
                format_confusion_matrix_ascii(cm_arr) + "\n", encoding="utf-8"
            ),
        )
        metrics["cm_txt"] = str(cm_txt_path)
        if plt is not None:
            cm_png = save_confusion_matrix_png(
                cm_arr,
                fig_dir / f"{ckpt_id}_{split}_cm.png",
                title=f"{ckpt_id} ({split.upper()} Confusion Matrix)",
            )
            metrics["cm_png"] = str(cm_png)

    run_id = (
        extra.get("run_id")
        or (csv_row.get("run_id") if csv_row else None)
        or ckpt_path.parent.name
    )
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

    model_cfg = ckpt.get("model_config") or {}
    model_type = str(
        extra.get("model_type")
        or (csv_row.get("model_type") if csv_row else None)
        or model_cfg.get("type")
        or type(model).__name__
    )
    num_params = (
        int(model.num_parameters())
        if hasattr(model, "num_parameters")
        else sum(p.numel() for p in model.parameters())
    )

    return {
        "checkpoint_id": ckpt_id,
        "checkpoint_path": str(ckpt_path),
        "sha256": live_sha,
        "sha256_verified": bool(verify_sha256),
        "split": split,
        "model_type": model_type,
        "num_params": num_params,
        "metrics": metrics,
    }


__all__ = ["evaluate_checkpoint", "resolve_eval_datamodule"]
