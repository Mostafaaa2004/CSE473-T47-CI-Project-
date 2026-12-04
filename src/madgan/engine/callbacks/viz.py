"""Single-pass reconstruction grid artifact callback, live dashboard, and TensorBoard logger."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image

from madgan.core.io import atomic_write_file
from madgan.core.types import LatentOutput, TrainState
from madgan.engine.callbacks.base import Callback
from madgan.metrics.base import format_tb_tag

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
except ImportError:
    plt = None  # type: ignore[assignment]
    GridSpec = None  # type: ignore[assignment]


def _is_notebook_environment() -> bool:
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is None:
            return False
        return type(ip).__name__ in {"ZMQInteractiveShell", "Shell"}
    except Exception:
        return False


def stitch_recon_grid(
    orig_chw: np.ndarray,
    recon_chw: np.ndarray,
    pad: int = 4,
) -> Image.Image:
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


def save_loss_curves_png(
    history: list[dict[str, Any]],
    output_path: str | Path,
    *,
    val_key: str = "val_mse",
    ylabel: str = "Per-Pixel MSE ([0, 1])",
    title: str = "Autoencoder Reconstruction Loss",
) -> Path | None:
    """Plot and save training & validation loss curves atomically."""
    if plt is None or not history:
        return None
    epochs = [row.get("epoch", i + 1) for i, row in enumerate(history)]
    train_loss = [row["train_loss"] for row in history if "train_loss" in row]
    val_vals = [row[val_key] for row in history if val_key in row]
    if not train_loss or not val_vals:
        return None

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(epochs[: len(train_loss)], train_loss, label="Train Loss", marker="o", markersize=3)
    ax.plot(epochs[: len(val_vals)], val_vals, label=f"Clean {val_key}", marker="s", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    def _write_png(tmp_path: Path) -> None:
        with tmp_path.open("wb") as f:
            fig.savefig(f, format="PNG", dpi=150)

    atomic_write_file(output_path, _write_png)
    plt.close(fig)
    return Path(output_path)


def _collect_val_class_batch(
    data: Any,
    val_loader: Any,
    num_classes: int = 10,
) -> torch.Tensor:
    if hasattr(data, "val_class_grid_batch"):
        return data.val_class_grid_batch(num_classes=num_classes)
    per_class: dict[int, torch.Tensor] = {}
    for xb, yb in val_loader:
        for img, lbl in zip(xb, yb):
            cls_id = int(lbl.item())
            if cls_id not in per_class:
                per_class[cls_id] = img.cpu()
        if len(per_class) >= num_classes:
            break
    ordered = [per_class[c] for c in sorted(per_class.keys())]
    return torch.stack(ordered, dim=0)


class ReconGridArtifactCallback(Callback):
    """Computes the 10-class VAL recon grid ONCE per interval into ``state.eval_artifacts``."""

    priority: int = 25

    def __init__(
        self,
        *,
        recon_every: int = 5,
        num_classes: int = 10,
        run_id: str | None = None,
        output_dir: str | Path | None = None,
        figures_dir: str | Path | None = None,
    ) -> None:
        self.recon_every = max(1, int(recon_every))
        self.num_classes = int(num_classes)
        self.run_id = run_id
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.figures_dir = Path(figures_dir) if figures_dir is not None else None
        self._last_recon_epoch: int | None = None

    def _compute_grid(
        self,
        trainer: Any,
        model: Any,
        state: TrainState,
        val_metrics: dict[str, Any],
    ) -> Image.Image:
        x_clean = _collect_val_class_batch(
            trainer._data, trainer._val_loader, num_classes=self.num_classes
        ).to(trainer.device)
        was_training = bool(model.training)
        model.eval()
        try:
            with torch.no_grad():
                out = model(x_clean)
                x_recon = out.x_recon if isinstance(out, LatentOutput) else out["x_recon"]
        finally:
            model.train(was_training)

        grid_img = stitch_recon_grid(
            x_clean.detach().cpu().numpy(),
            x_recon.detach().cpu().numpy(),
            pad=4,
        )
        np_rgb = np.asarray(grid_img, dtype=np.uint8)
        state.eval_artifacts["recon_grid"] = {
            "image": grid_img,
            "np_rgb": np_rgb,
            "epoch": int(state.epoch),
            "run_id": self.run_id or type(model).__name__,
            "val_mse": float(val_metrics.get("val_mse", val_metrics.get("val_loss", 0.0))),
        }
        return grid_img

    def on_eval_end(
        self,
        trainer: Any,
        model: Any,
        state: TrainState,
        val_metrics: dict[str, Any],
    ) -> None:
        epoch = max(1, int(state.epoch))
        max_ep = trainer._active_max_epochs
        is_final = max_ep is not None and epoch >= int(max_ep)
        if self._last_recon_epoch == epoch and not is_final:
            return
        if epoch == 1 or (epoch % self.recon_every == 0) or is_final:
            self._compute_grid(trainer, model, state, val_metrics)
            self._last_recon_epoch = epoch

    def on_train_end(self, trainer: Any, model: Any, state: TrainState) -> None:
        if getattr(trainer, "_was_interrupted", False):
            return
        if getattr(trainer, "_skip_completed_summary", None) is not None:
            return
        if self.output_dir is None and self.figures_dir is None:
            return

        grid_img = self._compute_grid(
            trainer,
            model,
            state,
            getattr(trainer, "_final_val_metrics", {}) or {},
        )
        run_id = self.run_id or (self.output_dir.name if self.output_dir else "run")
        paths_to_save: list[Path] = []
        if self.output_dir is not None:
            paths_to_save.append(self.output_dir / "recon_grid.png")
        if self.figures_dir is not None:
            paths_to_save.append(self.figures_dir / f"{run_id}_recon_grid.png")

        def _write_png(tmp_path: Path) -> None:
            with tmp_path.open("wb") as f:
                grid_img.save(f, format="PNG")

        for p in paths_to_save:
            atomic_write_file(p, _write_png)

        if self.figures_dir is not None and state.history:
            has_elbo = any("val_neg_elbo_beta1" in row for row in state.history)
            curves_path = save_loss_curves_png(
                state.history,
                self.figures_dir / f"{run_id}_curves.png",
                val_key="val_neg_elbo_beta1" if has_elbo else "val_mse",
                ylabel="Per-Image -ELBO (beta=1)" if has_elbo else "Per-Pixel MSE ([0, 1])",
                title=(
                    "VAE Training Loss & Clean VAL -ELBO (beta=1)"
                    if has_elbo
                    else "Autoencoder Reconstruction Loss"
                ),
            )
            if curves_path is not None:
                state.eval_artifacts["curves_png"] = str(curves_path)
        if paths_to_save:
            state.eval_artifacts["recon_grid_png"] = str(paths_to_save[0])

        # Enrich done.json with generated figure paths if CheckpointCallback wrote it earlier.
        if self.output_dir is not None:
            done_path = self.output_dir / "done.json"
            if done_path.exists():
                import json

                summary = json.loads(done_path.read_text(encoding="utf-8"))
                if paths_to_save:
                    summary["recon_grid"] = str(paths_to_save[0])
                if "curves_png" in state.eval_artifacts:
                    summary["curves_png"] = state.eval_artifacts["curves_png"]
                atomic_write_file(
                    done_path,
                    lambda tmp: tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8"),
                )


class LiveNotebookCallback(Callback):
    """Flicker-free live Matplotlib dashboard consuming ``state.eval_artifacts['recon_grid']``."""

    priority: int = 90

    def __init__(
        self,
        *,
        display_fn: Callable[..., Any] | None = None,
        enabled: bool | None = None,
        run_id: str | None = None,
    ) -> None:
        self._display_fn = display_fn
        self.enabled = _is_notebook_environment() if enabled is None else bool(enabled)
        self.run_id = run_id
        self._handle: Any = None
        self.completed_histories: dict[str, list[dict[str, Any]]] = {}
        self.completed_latent_dims: dict[str, int] = {}

    def _get_display_fn(self) -> Callable[..., Any] | None:
        if self._display_fn is not None:
            return self._display_fn
        try:
            from IPython.display import display

            return display
        except ImportError:
            return None

    def register_completed_run(
        self,
        run_id: str,
        history: list[dict[str, Any]],
        latent_dim: int | None = None,
    ) -> None:
        if history:
            self.completed_histories[str(run_id)] = [dict(row) for row in history]
            if latent_dim is not None and int(latent_dim) > 0:
                self.completed_latent_dims[str(run_id)] = int(latent_dim)

    def render_figure(self, run_id: str, state: TrainState, val_metrics: dict[str, Any]) -> Any:
        if plt is None or GridSpec is None or not state.history:
            return None

        epochs_x = [int(row.get("epoch", i + 1)) for i, row in enumerate(state.history)]
        tr_y = [float(row.get("train_loss", 0.0)) for row in state.history]
        val_key = (
            "val_neg_elbo_beta1"
            if "val_neg_elbo_beta1" in state.history[0]
            else ("val_mse" if "val_mse" in state.history[0] else "val_loss")
        )
        val_y = [float(row.get(val_key, 0.0)) for row in state.history]
        latent_dim = int(val_metrics.get("latent_dim") or 0)

        fig = plt.figure(figsize=(11.5, 5.6), dpi=110)
        gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 0.95], hspace=0.38, wspace=0.24)
        ax_loss = fig.add_subplot(gs[0, 0])
        ax_act = fig.add_subplot(gs[0, 1])
        ax_recon = fig.add_subplot(gs[1, :])

        for prev_id, prev_hist in self.completed_histories.items():
            if prev_id == run_id or not prev_hist:
                continue
            px = [int(r.get("epoch", i + 1)) for i, r in enumerate(prev_hist)]
            py = [float(r.get(val_key, r.get("val_loss", 0.0))) for r in prev_hist]
            ax_loss.plot(px, py, linestyle="--", alpha=0.35, linewidth=1.2, label=f"{prev_id} val")

        ax_loss.plot(epochs_x, tr_y, color="#2563EB", linewidth=1.8, marker="o", markersize=3, label="Train Loss")
        ax_loss.plot(epochs_x, val_y, color="#DC2626", linewidth=2.0, marker="s", markersize=3, label=f"Clean {val_key}")

        best_idx = int(np.argmin(val_y))
        ax_loss.scatter(
            [epochs_x[best_idx]],
            [val_y[best_idx]],
            marker="*",
            s=130,
            color="#F59E0B",
            edgecolors="#78350F",
            zorder=5,
            label=f"Best ({val_y[best_idx]:.5f})",
        )
        ax_loss.set_title(f"Loss — {run_id}", fontsize=10.5, fontweight="bold")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel(val_key)
        ax_loss.grid(True, alpha=0.3)
        ax_loss.legend(fontsize=8, loc="upper right")

        for prev_id, prev_hist in self.completed_histories.items():
            if prev_id == run_id or not prev_hist:
                continue
            prev_ldim = self.completed_latent_dims.get(prev_id)
            if not prev_ldim or "active_units" not in prev_hist[0]:
                continue
            px = [int(r.get("epoch", i + 1)) for i, r in enumerate(prev_hist)]
            py = [100.0 * float(r["active_units"]) / float(prev_ldim) for r in prev_hist]
            ax_act.plot(px, py, linestyle="--", alpha=0.35, linewidth=1.2, label=prev_id)

        if latent_dim > 0 and "active_units" in state.history[-1]:
            act_pct = [100.0 * float(r.get("active_units", 0)) / float(latent_dim) for r in state.history]
            ax_act.plot(
                epochs_x,
                act_pct,
                color="#059669",
                linewidth=2.0,
                marker="o",
                markersize=3,
                label=f"{run_id} ({int(state.history[-1]['active_units'])}/{latent_dim})",
            )
        ax_act.set_title("Active Latent Units (var > 0.01)", fontsize=10.5, fontweight="bold")
        ax_act.set_xlabel("Epoch")
        ax_act.set_ylabel("Active Units (%)")
        ax_act.set_ylim(0, 105)
        ax_act.grid(True, alpha=0.3)
        if ax_act.get_legend_handles_labels()[0]:
            ax_act.legend(fontsize=8, loc="lower right")

        ax_recon.axis("off")
        recon_art = state.eval_artifacts.get("recon_grid")
        if recon_art is not None:
            ax_recon.imshow(recon_art["np_rgb"])
            ax_recon.set_title(
                f"10-Class Clean VAL Reconstruction — {recon_art['run_id']} "
                f"(Epoch {recon_art['epoch']} | VAL MSE={recon_art['val_mse']:.5f})",
                fontsize=10.0,
            )
        else:
            ax_recon.text(
                0.5,
                0.5,
                "Waiting for reconstruction snapshot...",
                ha="center",
                va="center",
                fontsize=10,
                color="#64748B",
                transform=ax_recon.transAxes,
            )
        return fig

    def on_eval_end(
        self,
        trainer: Any,
        model: Any,
        state: TrainState,
        val_metrics: dict[str, Any],
    ) -> None:
        del trainer
        run_id = self.run_id or type(model).__name__
        if not self.enabled:
            return
        display_fn = self._get_display_fn()
        if display_fn is None:
            return
        fig = self.render_figure(run_id, state, val_metrics)
        if fig is None:
            return
        try:
            if self._handle is None:
                self._handle = display_fn(fig, display_id=True)
            else:
                self._handle.update(fig)
        finally:
            if plt is not None:
                plt.close(fig)

    def on_train_end(self, trainer: Any, model: Any, state: TrainState) -> None:
        if getattr(trainer, "_was_interrupted", False):
            return
        run_id = self.run_id or type(model).__name__
        if state.history:
            latent_dim = state.history[-1].get("latent_dim")
            self.register_completed_run(run_id, state.history, latent_dim=latent_dim)


class TensorBoardCallback(Callback):
    """Logs metrics (via ``format_tb_tag``) and cached recon grids to TensorBoard."""

    priority: int = 90

    def __init__(
        self,
        log_dir: str | Path,
        *,
        recon_every: int = 5,
        writer: Any | None = None,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.recon_every = max(1, int(recon_every))
        self.writer: Any = writer
        self.enabled: bool = writer is not None
        self._last_recon_epoch: int | None = None

        if self.writer is None:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.log_dir.mkdir(parents=True, exist_ok=True)
                self.writer = SummaryWriter(log_dir=str(self.log_dir))
                self.enabled = True
            except ImportError:
                self.writer = None
                self.enabled = False

    def on_eval_end(
        self,
        trainer: Any,
        model: Any,
        state: TrainState,
        val_metrics: dict[str, Any],
    ) -> None:
        del trainer, model
        if not self.enabled or self.writer is None:
            return

        step = int(state.global_step) if state.global_step > 0 else int(state.epoch)
        self.writer.add_scalar("progress/epoch", float(state.epoch), global_step=step)
        if state.history:
            last_hist = state.history[-1]
            for tr_k in ("train_loss", "train_recon_loss", "train_kl", "effective_beta"):
                if tr_k in last_hist and isinstance(last_hist[tr_k], (int, float)):
                    self.writer.add_scalar(
                        format_tb_tag(tr_k),
                        float(last_hist[tr_k]),
                        global_step=step,
                    )

        for key, value in val_metrics.items():
            if key == "confusion_matrix":
                continue
            if isinstance(value, (int, float)):
                self.writer.add_scalar(format_tb_tag(key), float(value), global_step=step)

        self.writer.add_scalar(
            "system/peak_gpu_mb",
            round(state.peak_gpu_bytes / (1024.0 * 1024.0), 2),
            global_step=step,
        )

        recon_art = state.eval_artifacts.get("recon_grid")
        if recon_art is not None and self._last_recon_epoch != recon_art["epoch"]:
            img_chw = np.transpose(recon_art["np_rgb"], (2, 0, 1))
            self.writer.add_image("recon/val_10class", img_chw, global_step=step)
            self._last_recon_epoch = int(recon_art["epoch"])

        self.writer.flush()

    def close(self) -> None:
        if self.writer is not None:
            try:
                self.writer.close()
            finally:
                self.writer = None
                self.enabled = False

    def on_interrupt(self, trainer: Any, model: Any, state: TrainState) -> None:
        del trainer, model, state
        self.close()

    def on_exception(
        self,
        trainer: Any,
        model: Any,
        state: TrainState,
        exc: BaseException,
    ) -> None:
        del trainer, model, state, exc
        self.close()

    def on_train_end(self, trainer: Any, model: Any, state: TrainState) -> None:
        del trainer, model, state
        self.close()


__all__ = [
    "LiveNotebookCallback",
    "ReconGridArtifactCallback",
    "TensorBoardCallback",
    "save_loss_curves_png",
    "stitch_recon_grid",
]
