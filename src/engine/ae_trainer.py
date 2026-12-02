"""Autoencoder trainer (ConvAE and future ConvVAE) with 10-class reconstruction grids."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.data.dataset import get_one_val_index_per_class, uint8_hwc_to_float_chw
from src.engine.base_trainer import BaseTrainer
from src.engine.factories import measure_inference_time
from src.models.autoencoder import add_gaussian_noise, count_parameters
from src.utils.checkpoint import atomic_write_file, mark_run_done, update_peak_gpu_bytes

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def _stitch_recon_grid(orig_chw: np.ndarray, recon_chw: np.ndarray, pad: int = 4) -> Image.Image:
    """Stitch N original images (top row) and N reconstructed images (bottom row) into a PNG."""
    orig = np.asarray(orig_chw, dtype=np.float32)
    recon = np.asarray(recon_chw, dtype=np.float32)
    n_imgs, _, h, w = orig.shape

    orig_hwc = np.clip(np.transpose(orig, (0, 2, 3, 1)) * 255.0, 0.0, 255.0).astype(np.uint8)
    recon_hwc = np.clip(np.transpose(recon, (0, 2, 3, 1)) * 255.0, 0.0, 255.0).astype(np.uint8)

    canvas_w = n_imgs * w + (n_imgs + 1) * pad
    canvas_h = 2 * h + 3 * pad
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

    y1 = 2 * pad + h
    for idx in range(n_imgs):
        x0 = pad + idx * (w + pad)
        canvas[pad : pad + h, x0 : x0 + w] = orig_hwc[idx]
        canvas[y1 : y1 + h, x0 : x0 + w] = recon_hwc[idx]

    return Image.fromarray(canvas, mode="RGB")


def save_10class_recon_grid(
    model: nn.Module,
    npz_data: dict[str, np.ndarray] | None,
    val_loader: Any,
    device: torch.device,
    output_path: str | Path,
    num_classes: int = 10,
) -> Path:
    """Save a 10-column VAL reconstruction grid covering one clean image per class 0..9."""
    model.eval()
    if npz_data is not None:
        indices = get_one_val_index_per_class(npz_data, num_classes=num_classes)
        imgs_np = np.stack(
            [uint8_hwc_to_float_chw(npz_data["images"][int(i)]) for i in indices], axis=0
        )
        x_clean = torch.from_numpy(imgs_np).to(device)
    else:
        per_class: dict[int, torch.Tensor] = {}
        for xb, yb in val_loader:
            for img, lbl in zip(xb, yb):
                cls_id = int(lbl.item())
                if cls_id not in per_class:
                    per_class[cls_id] = img
            if len(per_class) >= num_classes:
                break
        ordered = [per_class[c] for c in sorted(per_class.keys())]
        x_clean = torch.stack(ordered, dim=0).to(device)

    with torch.no_grad():
        outputs = model(x_clean)
        x_recon = outputs["x_recon"]

    grid_img = _stitch_recon_grid(
        x_clean.detach().cpu().numpy(),
        x_recon.detach().cpu().numpy(),
        pad=4,
    )

    def _write_png(tmp_path: Path) -> None:
        with tmp_path.open("wb") as f:
            grid_img.save(f, format="PNG")

    atomic_write_file(output_path, _write_png)
    return Path(output_path)


def save_ae_curves_png(history: list[dict[str, Any]], output_path: str | Path) -> Path | None:
    """Plot and save AE training & validation MSE curves atomically."""
    if plt is None or not history:
        return None
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_mse = [row["val_mse"] for row in history]

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(epochs, train_loss, label="Train MSE", marker="o", markersize=3)
    ax.plot(epochs, val_mse, label="VAL Clean MSE", marker="s", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Per-Pixel MSE ([0, 1])")
    ax.set_title("Autoencoder Reconstruction Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    def _write_png(tmp_path: Path) -> None:
        with tmp_path.open("wb") as f:
            fig.savefig(f, format="PNG", dpi=150)

    atomic_write_file(output_path, _write_png)
    plt.close(fig)
    return Path(output_path)


class AETrainer(BaseTrainer):
    """Crash-safe epoch trainer for ``BaseAutoencoder`` subclasses."""

    def __init__(
        self,
        *args: Any,
        npz_data: dict[str, np.ndarray] | None = None,
        figures_dir: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.npz_data = npz_data
        self.figures_dir = Path(figures_dir) if figures_dir is not None else None
        self.noise_std = float(self.cfg.get("train", {}).get("noise_std", 0.0))

    def train_step(self, batch: Any) -> dict[str, torch.Tensor]:
        x_clean = batch[0] if isinstance(batch, (tuple, list)) else batch
        x_clean = x_clean.to(self.device, non_blocking=True)
        x_in = add_gaussian_noise(x_clean, self.noise_std) if self.noise_std > 0.0 else x_clean

        self.optimizer.zero_grad(set_to_none=True)
        outputs = self.model(x_in)
        loss_dict = self.loss_fn(outputs, x_clean)
        loss_dict["loss"].backward()
        self.optimizer.step()
        return loss_dict

    def evaluate_val(self) -> dict[str, float]:
        self.model.eval()
        mse_sum = nn.MSELoss(reduction="sum")
        total_se = 0.0
        total_elems = 0
        latents: list[np.ndarray] = []

        with torch.no_grad():
            for batch in self.loaders["val"]:
                x_clean = batch[0] if isinstance(batch, (tuple, list)) else batch
                x_clean = x_clean.to(self.device, non_blocking=True)
                outputs = self.model(x_clean)
                total_se += float(mse_sum(outputs["x_recon"], x_clean).item())
                total_elems += int(x_clean.numel())
                feats = self.model.extract_features(x_clean)
                latents.append(feats.detach().cpu().numpy())

        val_mse = total_se / float(max(1, total_elems))
        z_val = np.concatenate(latents, axis=0)
        threshold = float(self.cfg["protocol"]["active_unit_var_threshold"])
        z_var = np.var(z_val, axis=0)
        active_units = int(np.sum(z_var > threshold))
        latent_dim = int(z_val.shape[1])

        return {
            "val_mse": float(val_mse),
            "val_loss": float(val_mse),
            "active_units": active_units,
            "latent_dim": latent_dim,
            "active_unit_ratio": float(active_units / max(1, latent_dim)),
        }

    def fit(self, stop_after_epoch: int | None = None) -> dict[str, Any]:
        status, state = self._init_or_resume()
        if status == "done":
            return state

        epochs = int(self.cfg.get("train", {}).get("epochs", 40))
        start_epoch = int(state["epoch"]) + 1
        global_step = int(state["global_step"])
        best_val_mse = float(state["best_val"])
        no_improve = int(state["no_improve_evals"])
        history: list[dict[str, Any]] = list(state["history"])
        prev_time_sec = float(state["prev_time_sec"])
        prev_peak_gpu_bytes = int(state["prev_peak_gpu_bytes"])
        run_id = str(self.cfg["run_id"])

        session_start = time.perf_counter()
        try:
            for epoch in range(start_epoch, epochs + 1):
                self.model.train()
                tr_loss_sum = 0.0
                tr_elems = 0

                for batch in self.loaders["train"]:
                    x_clean = batch[0] if isinstance(batch, (tuple, list)) else batch
                    loss_dict = self.train_step(batch)
                    elems = int(x_clean.numel())
                    tr_loss_sum += float(loss_dict["loss"].item()) * elems
                    tr_elems += elems
                    global_step += 1

                if self.scheduler is not None:
                    self.scheduler.step()

                train_loss = tr_loss_sum / float(max(1, tr_elems))
                val_stats = self.evaluate_val()
                total_time_sec = prev_time_sec + (time.perf_counter() - session_start)

                is_best = val_stats["val_mse"] < best_val_mse
                if is_best:
                    best_val_mse = val_stats["val_mse"]
                    no_improve = 0
                else:
                    no_improve += 1

                peak_mb_preview = round(
                    update_peak_gpu_bytes(prev_peak_gpu_bytes) / (1024.0 * 1024.0), 2
                )
                history.append(
                    {
                        "epoch": epoch,
                        "global_step": global_step,
                        "train_loss": round(train_loss, 6),
                        "val_mse": round(val_stats["val_mse"], 6),
                        "best_val_mse": round(best_val_mse, 6),
                        "active_units": val_stats["active_units"],
                        "elapsed_sec": round(total_time_sec, 2),
                        "peak_gpu_mb": peak_mb_preview,
                    }
                )

                prev_peak_gpu_bytes = self._save_state(
                    epoch=epoch,
                    global_step=global_step,
                    best_val=best_val_mse,
                    no_improve_evals=no_improve,
                    history=history,
                    total_time_sec=total_time_sec,
                    prev_peak_gpu_bytes=prev_peak_gpu_bytes,
                    is_best=is_best,
                )

                if stop_after_epoch is not None and epoch >= int(stop_after_epoch):
                    self.tracker.interrupt(
                        total_train_time_sec=round(total_time_sec, 3),
                        peak_gpu_mem_mb=round(prev_peak_gpu_bytes / (1024.0 * 1024.0), 2),
                    )
                    return {
                        "status": "interrupted",
                        "run_id": run_id,
                        "epoch": epoch,
                        "global_step": global_step,
                        "best_val_mse": best_val_mse,
                    }

            self._reload_best_weights()
            final_val = self.evaluate_val()
            inf_stats = measure_inference_time(self.model, self.loaders["val"], self.device)

            grid_path = save_10class_recon_grid(
                self.model,
                self.npz_data,
                self.loaders["val"],
                self.device,
                self.run_dir / "recon_grid.png",
            )
            curves_path = None
            if self.figures_dir is not None:
                save_10class_recon_grid(
                    self.model,
                    self.npz_data,
                    self.loaders["val"],
                    self.device,
                    self.figures_dir / f"{run_id}_recon_grid.png",
                )
                curves_path = save_ae_curves_png(history, self.figures_dir / f"{run_id}_curves.png")

            final_time_sec = prev_time_sec + (time.perf_counter() - session_start)
            final_peak_bytes = update_peak_gpu_bytes(prev_peak_gpu_bytes)
            peak_gpu_mb = round(final_peak_bytes / (1024.0 * 1024.0), 2)

            best_pt_path, best_sha = self._register_best_checkpoint(
                val_metric_name="val_mse",
                val_metric_value=final_val["val_mse"],
                split_regime="100pct",
            )

            summary = {
                "run_id": run_id,
                "task": self.cfg["task"],
                "latent_dim": int(final_val["latent_dim"]),
                "noise_std": float(self.noise_std),
                "epochs": epochs,
                "seed": int(self.cfg.get("seed", self.cfg["splits"]["base_train_seed"])),
                "encoder_params": int(count_parameters(self.model.encoder)),
                "num_params": int(count_parameters(self.model)),
                "best_val_mse": float(final_val["val_mse"]),
                "val_metrics": final_val,
                "inference_ms_per_img": inf_stats["ms_per_image"],
                "total_train_time_sec": round(final_time_sec, 3),
                "peak_gpu_mem_mb": peak_gpu_mb,
                "best_checkpoint_path": best_pt_path,
                "best_checkpoint_sha256": best_sha,
                "recon_grid": str(grid_path),
                "curves_png": str(curves_path) if curves_path else None,
            }
            mark_run_done(self.run_dir, summary)
            self.tracker.finish(
                total_train_time_sec=round(final_time_sec, 3),
                peak_gpu_mem_mb=peak_gpu_mb,
                inference_ms_per_img=inf_stats["ms_per_image"],
                best_checkpoint_path=best_pt_path,
                best_checkpoint_sha256=best_sha,
                val_metrics=final_val,
            )
            return summary
        except BaseException as exc:
            self.tracker.fail(exc)
            raise
