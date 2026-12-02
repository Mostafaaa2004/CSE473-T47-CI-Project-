"""Autoencoder trainer (ConvAE and future ConvVAE) with 10-class reconstruction grids."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image

from src.data.dataset import get_one_val_index_per_class, make_dataloaders, uint8_hwc_to_float_chw
from src.engine.base_trainer import BaseTrainer
from src.engine.factories import build_optimizer, measure_inference_time
from src.engine.tracker import RunTracker
from src.losses import build_loss
from src.models.autoencoder import add_gaussian_noise, count_parameters
from src.models.registry import build_model
from src.utils.checkpoint import (
    atomic_write_file,
    get_run_paths,
    load_checkpoint,
    mark_run_done,
    update_peak_gpu_bytes,
)
from src.utils.config import PROJECT_ROOT, deep_merge, load_base_config, load_config
from src.utils.seed import set_seed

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


def _extract_latents_from_outputs(
    model: nn.Module,
    outputs: dict[str, torch.Tensor],
    x_clean: torch.Tensor,
) -> torch.Tensor:
    """Reuse latent tensor from model forward outputs before falling back to extract_features()."""
    if "mu" in outputs:
        return outputs["mu"]
    if "z" in outputs:
        return outputs["z"]
    return model.extract_features(x_clean)


def _build_10class_recon_grid_image(
    model: nn.Module,
    npz_data: dict[str, np.ndarray] | None,
    val_loader: Any,
    device: torch.device,
    num_classes: int = 10,
) -> Image.Image:
    """Build a 10-column VAL reconstruction grid Image covering one clean image per class 0..9."""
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

    return _stitch_recon_grid(
        x_clean.detach().cpu().numpy(),
        x_recon.detach().cpu().numpy(),
        pad=4,
    )


def save_10class_recon_grid(
    model: nn.Module,
    npz_data: dict[str, np.ndarray] | None,
    val_loader: Any,
    device: torch.device,
    output_path: str | Path,
    num_classes: int = 10,
    extra_output_paths: list[str | Path] | None = None,
) -> Path:
    """Save a 10-column VAL reconstruction grid covering one clean image per class 0..9."""
    grid_img = _build_10class_recon_grid_image(
        model=model,
        npz_data=npz_data,
        val_loader=val_loader,
        device=device,
        num_classes=num_classes,
    )

    def _write_png(tmp_path: Path) -> None:
        with tmp_path.open("wb") as f:
            grid_img.save(f, format="PNG")

    atomic_write_file(output_path, _write_png)
    for extra_path in extra_output_paths or []:
        atomic_write_file(extra_path, _write_png)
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
                feats = _extract_latents_from_outputs(self.model, outputs, x_clean)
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
        history: list[dict[str, Any]] = list(state["history"])
        prev_time_sec = float(state["prev_time_sec"])
        prev_peak_gpu_bytes = int(state["prev_peak_gpu_bytes"])
        run_id = str(self.tracker.run_id)
        loss_reduction = str(getattr(self.loss_fn, "reduction", "mean")).lower()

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
                    loss_val = float(loss_dict["loss"].item())
                    tr_loss_sum += loss_val if loss_reduction == "sum" else (loss_val * elems)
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

                peak_mb_preview = round(
                    update_peak_gpu_bytes(prev_peak_gpu_bytes, device=self.device)
                    / (1024.0 * 1024.0),
                    2,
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
                    no_improve_evals=0,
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

            extra_grids = (
                [self.figures_dir / f"{run_id}_recon_grid.png"]
                if self.figures_dir is not None
                else None
            )
            grid_path = save_10class_recon_grid(
                self.model,
                self.npz_data,
                self.loaders["val"],
                self.device,
                self.run_dir / "recon_grid.png",
                extra_output_paths=extra_grids,
            )
            curves_path = None
            if self.figures_dir is not None:
                curves_path = save_ae_curves_png(history, self.figures_dir / f"{run_id}_curves.png")

            final_time_sec = prev_time_sec + (time.perf_counter() - session_start)
            final_peak_bytes = update_peak_gpu_bytes(prev_peak_gpu_bytes, device=self.device)
            peak_gpu_mb = round(final_peak_bytes / (1024.0 * 1024.0), 2)

            seed_val = int(self.cfg.get("seed", self.cfg["splits"]["base_train_seed"]))
            ckpt_id = f"{run_id}_100pct_seed{seed_val}"
            best_pt_path, best_sha = self._register_best_checkpoint(
                val_metric_name="val_mse",
                val_metric_value=final_val["val_mse"],
                split_regime="100pct",
                checkpoint_id=ckpt_id,
            )
            bottleneck_params = (
                int(count_parameters(self.model.fc_z)) if hasattr(self.model, "fc_z") else 0
            )
            best_rel_path = (
                self._relative_to_results(Path(best_pt_path)) if best_pt_path is not None else None
            )

            summary = {
                "run_id": run_id,
                "task": self.cfg["task"],
                "latent_dim": int(final_val["latent_dim"]),
                "noise_std": float(self.noise_std),
                "epochs": epochs,
                "seed": seed_val,
                "encoder_params": int(count_parameters(self.model.encoder)),
                "bottleneck_params": bottleneck_params,
                "num_params": int(count_parameters(self.model)),
                "best_val_mse": float(final_val["val_mse"]),
                "val_metrics": final_val,
                "inference_ms_per_img": inf_stats["ms_per_image"],
                "total_train_time_sec": round(final_time_sec, 3),
                "peak_gpu_mem_mb": peak_gpu_mb,
                "best_checkpoint_id": ckpt_id if best_pt_path is not None else None,
                "best_checkpoint_path": best_pt_path,
                "best_checkpoint_rel_path": best_rel_path,
                "best_checkpoint_sha256": best_sha,
                "recon_grid": str(grid_path),
                "recon_grid_rel_path": self._relative_to_results(grid_path),
                "curves_png": str(curves_path) if curves_path else None,
                "curves_rel_path": self._relative_to_results(curves_path) if curves_path else None,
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
        except KeyboardInterrupt:
            interrupted_sec = prev_time_sec + (time.perf_counter() - session_start)
            interrupted_bytes = update_peak_gpu_bytes(prev_peak_gpu_bytes, device=self.device)
            self.tracker.interrupt(
                total_train_time_sec=round(interrupted_sec, 3),
                peak_gpu_mem_mb=round(interrupted_bytes / (1024.0 * 1024.0), 2),
            )
            raise
        except BaseException as exc:
            self.tracker.fail(exc)
            raise


def run_ae_interrupt_resume_smoke_test(device: torch.device | None = None) -> dict[str, Any]:
    """Run an isolated 4-epoch ConvAE smoke test: interrupt at 2, resume to 4, skip when done."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.RandomState(47)
    images = rng.randint(0, 255, size=(60, 64, 64, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(10, dtype=np.int64), 6)
    npz_data = {
        "images": images,
        "labels": labels,
        "train_idx": np.array([c * 6 + i for c in range(10) for i in range(4)], dtype=np.int64),
        "val_idx": np.array([c * 6 + 4 for c in range(10)], dtype=np.int64),
        "test_idx": np.array([c * 6 + 5 for c in range(10)], dtype=np.int64),
        "train_10pct_idx": np.array([c * 6 for c in range(10)], dtype=np.int64),
    }

    with tempfile.TemporaryDirectory(prefix="ae_smoke_") as tmp_dir:
        res_root = Path(tmp_dir) / "results"
        run_id = "ae_smoke"
        run_dir = res_root / "artifacts" / run_id
        cfg = deep_merge(
            load_base_config(),
            {
                "run_id": run_id,
                "task": "ae",
                "seed": 47,
                "model": {
                    "type": "conv_ae",
                    "encoder_channels": [16, 32, 64, 128],
                    "latent_dim": 32,
                },
                "loss": {"type": "ae_mse"},
                "optimizer": {"type": "adam", "lr": 1e-3},
                "scheduler": {"type": "none"},
                "train": {"epochs": 4, "batch_size": 16, "noise_std": 0.0, "num_workers": 0},
            },
        )

        def _make_trainer() -> AETrainer:
            set_seed(47)
            loaders = make_dataloaders(
                npz_data, batch_size=16, augment_train=False, seed=47, num_workers=0
            )
            model = build_model(cfg["model"]).to(dev)
            loss_fn = build_loss(cfg["loss"])
            opt = build_optimizer(model.parameters(), cfg["optimizer"])
            tracker = RunTracker(run_id, "ae", cfg, runs_dir=res_root / "runs", member="smoke")
            return AETrainer(
                model=model,
                loss_fn=loss_fn,
                optimizer=opt,
                scheduler=None,
                loaders=loaders,
                tracker=tracker,
                cfg=cfg,
                device=dev,
                run_dir=run_dir,
                checkpoints_csv=res_root / "checkpoints.csv",
                results_root=res_root,
                npz_data=npz_data,
                figures_dir=res_root / "figures",
            )

        res_int = _make_trainer().fit(stop_after_epoch=2)
        if res_int.get("status") != "interrupted" or int(res_int.get("epoch", 0)) != 2:
            raise AssertionError(f"Expected interrupt at epoch 2, got {res_int}")

        rpaths = get_run_paths(run_dir)
        if not rpaths["last_pt"].exists() or rpaths["done_json"].exists():
            raise AssertionError("Checkpoint state mismatch after epoch-2 interrupt.")

        res_done = _make_trainer().fit()
        if not rpaths["done_json"].exists():
            raise AssertionError("done.json was not written after resuming to epoch 4.")

        ckpt = load_checkpoint(rpaths["last_pt"])
        epochs_logged = [int(row["epoch"]) for row in ckpt["history"]]
        if epochs_logged != [1, 2, 3, 4]:
            raise AssertionError(f"Expected epochs [1, 2, 3, 4], got {epochs_logged}")

        with Image.open(run_dir / "recon_grid.png") as grid_img:
            grid_size = list(grid_img.size)
        if grid_size != [684, 140]:
            raise AssertionError(f"Unexpected recon grid size {grid_size}; expected [684, 140]")

        if not (res_root / "checkpoints.csv").exists():
            raise AssertionError("checkpoints.csv was not created by smoke test.")

        res_skip = _make_trainer().fit()
        if float(res_skip["best_val_mse"]) != float(res_done["best_val_mse"]):
            raise AssertionError("Skip-on-done returned different best_val_mse.")

        return {
            "status": "passed",
            "epochs_completed": 4,
            "best_val_mse": float(res_done["best_val_mse"]),
            "grid_size": grid_size,
        }


def summarize_ae_sweep(
    sweep_path: str | Path,
    results_root: str | Path,
    probe_scores: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Aggregate finished Part A AE runs from a sweep YAML and select the winning checkpoint."""
    s_path = Path(sweep_path).expanduser()
    if not s_path.is_absolute():
        s_path = (PROJECT_ROOT / s_path).resolve()
    else:
        s_path = s_path.resolve()
    if not s_path.exists():
        raise FileNotFoundError(f"Sweep YAML not found: {s_path}")

    sweep = yaml.safe_load(s_path.read_text(encoding="utf-8"))
    sweep_id = str(sweep["sweep_id"])
    res_root = Path(results_root).expanduser().resolve()

    run_summaries: list[dict[str, Any]] = []
    for rel_cfg in sweep["runs"]:
        cfg_path = Path(rel_cfg)
        if not cfg_path.is_absolute():
            cfg_path = (PROJECT_ROOT / cfg_path).resolve()
        run_cfg = load_config(cfg_path)
        run_id = str(run_cfg["run_id"])
        done_path = res_root / "artifacts" / run_id / "done.json"
        if not done_path.exists():
            raise FileNotFoundError(
                f"Cannot summarize sweep '{sweep_id}': missing finished run artifact {done_path}"
            )
        run_summaries.append(json.loads(done_path.read_text(encoding="utf-8")))

    if not run_summaries:
        raise ValueError(f"Sweep '{sweep_id}' has no runs.")

    selection = dict(sweep.get("selection") or {})
    metric = str(selection.get("metric", "val_mse"))
    allowed = selection.get("allowed_metrics")
    if allowed and metric not in allowed:
        raise ValueError(
            f"Selection metric {metric!r} is not in allowed_metrics={list(allowed)}."
        )

    if metric == "val_mse":
        winner = min(run_summaries, key=lambda r: float(r["best_val_mse"]))
    elif metric == "manual_run_id":
        manual_id = selection.get("manual_run_id")
        if not manual_id:
            raise ValueError("selection.metric='manual_run_id' requires a non-empty manual_run_id.")
        matches = [r for r in run_summaries if r["run_id"] == manual_id]
        if not matches:
            raise ValueError(
                f"manual_run_id={manual_id!r} not found among runs {[r['run_id'] for r in run_summaries]}."
            )
        winner = matches[0]
    elif metric == "val_probe_macro_f1":
        if not probe_scores:
            raise ValueError(
                "selection.metric='val_probe_macro_f1' requires probe_scores={run_id: macro_f1}."
            )
        missing = [r["run_id"] for r in run_summaries if r["run_id"] not in probe_scores]
        if missing:
            raise ValueError(f"probe_scores missing entries for AE runs: {missing}")
        winner = max(run_summaries, key=lambda r: float(probe_scores[r["run_id"]]))
    else:
        raise ValueError(f"Unsupported AE selection metric: {metric!r}")

    summary = {
        "sweep_id": sweep_id,
        "selection_metric": metric,
        "num_runs": len(run_summaries),
        "runs": run_summaries,
        "winner": winner,
    }
    summary_path = res_root / "artifacts" / sweep_id / f"{sweep_id}_summary.json"
    atomic_write_file(
        summary_path,
        lambda tmp: tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8"),
    )
    return summary
