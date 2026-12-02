"""Live notebook dashboard (IPython display_handle) and TensorBoard logging for AE training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
except ImportError:
    plt = None
    GridSpec = None


def _is_notebook_environment() -> bool:
    """Return True when running inside an interactive Jupyter or Google Colab kernel."""
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is None:
            return False
        return type(ip).__name__ in {"ZMQInteractiveShell", "Shell"}
    except Exception:
        return False


def compose_callbacks(
    *callbacks: Callable[[dict[str, Any]], None] | None,
) -> Callable[[dict[str, Any]], None] | None:
    """Compose multiple epoch-end callbacks into one callable, ignoring None entries."""
    active = [cb for cb in callbacks if cb is not None]
    if not active:
        return None

    def _dispatch(event: dict[str, Any]) -> None:
        for cb in active:
            cb(event)

    return _dispatch


class LiveAEPlotter:
    """Flicker-free live Matplotlib dashboard updated in-place via IPython display_handle."""

    def __init__(
        self,
        recon_every: int = 5,
        display_fn: Callable[..., Any] | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.recon_every = max(1, int(recon_every))
        self._display_fn = display_fn
        self.enabled = _is_notebook_environment() if enabled is None else bool(enabled)
        self._handle: Any = None
        self.completed_histories: dict[str, list[dict[str, Any]]] = {}
        self.completed_latent_dims: dict[str, int] = {}
        self._last_recon_image: np.ndarray | None = None
        self._last_recon_meta: tuple[str, int, int, float] | None = None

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
        """Register a completed run's history for faded overlay comparison on later runs."""
        if history:
            self.completed_histories[str(run_id)] = [dict(row) for row in history]
            if latent_dim is not None and int(latent_dim) > 0:
                self.completed_latent_dims[str(run_id)] = int(latent_dim)

    def _maybe_update_recon_preview(self, event: dict[str, Any]) -> None:
        epoch = int(event["epoch"])
        epochs = int(event["epochs"])
        if epoch != 1 and (epoch % self.recon_every != 0) and epoch < epochs:
            return

        model = event.get("model")
        val_loader = event.get("val_loader")
        device = event.get("device")
        if model is None or val_loader is None or device is None:
            return

        from src.engine.ae_trainer import _build_10class_recon_grid_image

        was_training = bool(model.training)
        try:
            grid_img = _build_10class_recon_grid_image(
                model=model,
                npz_data=event.get("npz_data"),
                val_loader=val_loader,
                device=device,
            )
            self._last_recon_image = np.asarray(grid_img, dtype=np.uint8)
            self._last_recon_meta = (
                str(event["run_id"]),
                epoch,
                epochs,
                float(event["val_mse"]),
            )
        finally:
            if was_training:
                model.train()

    def render_figure(self, event: dict[str, Any]) -> Any:
        """Render the 2-row live training dashboard figure for the current epoch."""
        if plt is None or GridSpec is None:
            return None

        history = event.get("history") or []
        if not history:
            return None

        run_id = str(event["run_id"])
        epochs_x = [int(row["epoch"]) for row in history]
        tr_y = [float(row["train_loss"]) for row in history]
        val_y = [float(row["val_mse"]) for row in history]
        latent_dim = int(event.get("latent_dim") or 0)

        fig = plt.figure(figsize=(11.5, 5.6), dpi=110)
        gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 0.95], hspace=0.38, wspace=0.24)
        ax_loss = fig.add_subplot(gs[0, 0])
        ax_act = fig.add_subplot(gs[0, 1])
        ax_recon = fig.add_subplot(gs[1, :])

        # Top-left: Loss curves + faded completed runs + best VAL MSE star marker.
        for prev_id, prev_hist in self.completed_histories.items():
            if prev_id == run_id or not prev_hist:
                continue
            px = [int(r["epoch"]) for r in prev_hist]
            py = [float(r["val_mse"]) for r in prev_hist]
            ax_loss.plot(px, py, linestyle="--", alpha=0.35, linewidth=1.2, label=f"{prev_id} val")

        ax_loss.plot(epochs_x, tr_y, color="#2563EB", linewidth=1.8, marker="o", markersize=3, label="Train Loss")
        ax_loss.plot(epochs_x, val_y, color="#DC2626", linewidth=2.0, marker="s", markersize=3, label="Clean VAL MSE")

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
        ax_loss.set_title(f"Reconstruction Loss — {run_id}", fontsize=10.5, fontweight="bold")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Per-Pixel MSE")
        ax_loss.grid(True, alpha=0.3)
        ax_loss.legend(fontsize=8, loc="upper right")

        # Top-right: Active latent units (%).
        for prev_id, prev_hist in self.completed_histories.items():
            if prev_id == run_id or not prev_hist:
                continue
            prev_ldim = self.completed_latent_dims.get(prev_id)
            if not prev_ldim:
                continue
            px = [int(r["epoch"]) for r in prev_hist]
            py = [100.0 * float(r["active_units"]) / float(prev_ldim) for r in prev_hist]
            ax_act.plot(px, py, linestyle="--", alpha=0.35, linewidth=1.2, label=f"{prev_id}")

        if latent_dim > 0:
            act_pct = [100.0 * float(row["active_units"]) / float(latent_dim) for row in history]
            ax_act.plot(
                epochs_x,
                act_pct,
                color="#059669",
                linewidth=2.0,
                marker="o",
                markersize=3,
                label=f"{run_id} ({int(history[-1]['active_units'])}/{latent_dim})",
            )
        ax_act.set_title("Active Latent Units (var > 0.01)", fontsize=10.5, fontweight="bold")
        ax_act.set_xlabel("Epoch")
        ax_act.set_ylabel("Active Units (%)")
        ax_act.set_ylim(0, 105)
        ax_act.grid(True, alpha=0.3)
        ax_act.legend(fontsize=8, loc="lower right")

        # Bottom row: 10-class clean VAL reconstruction preview.
        ax_recon.axis("off")
        if self._last_recon_image is not None and self._last_recon_meta is not None:
            r_id, r_ep, r_eps, r_mse = self._last_recon_meta
            ax_recon.imshow(self._last_recon_image)
            ax_recon.set_title(
                f"10-Class Clean VAL Reconstruction (Top: Original, Bottom: Reconstructed) — "
                f"{r_id} (Epoch {r_ep}/{r_eps} | VAL MSE={r_mse:.5f})",
                fontsize=10.0,
            )
        else:
            ax_recon.text(
                0.5,
                0.5,
                "Waiting for first reconstruction snapshot...",
                ha="center",
                va="center",
                fontsize=10,
                color="#64748B",
                transform=ax_recon.transAxes,
            )

        return fig

    def on_epoch_end(self, event: dict[str, Any]) -> None:
        """Update reconstruction cache, record completed run history, and refresh live widget."""
        self._maybe_update_recon_preview(event)
        run_id = str(event["run_id"])
        if int(event["epoch"]) >= int(event["epochs"]):
            self.register_completed_run(
                run_id=run_id,
                history=list(event.get("history") or []),
                latent_dim=event.get("latent_dim"),
            )

        if not self.enabled:
            return
        display_fn = self._get_display_fn()
        if display_fn is None:
            return

        fig = self.render_figure(event)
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


class TensorBoardAELogger:
    """Optional TensorBoard scalar & 10-class reconstruction logger (no-op if unavailable)."""

    def __init__(
        self,
        log_dir: str | Path,
        recon_every: int = 5,
        writer: Any | None = None,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.recon_every = max(1, int(recon_every))
        self.writer: Any = writer
        self.enabled: bool = writer is not None

        if self.writer is None:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.log_dir.mkdir(parents=True, exist_ok=True)
                self.writer = SummaryWriter(log_dir=str(self.log_dir))
                self.enabled = True
            except ImportError:
                self.writer = None
                self.enabled = False

    def on_epoch_end(self, event: dict[str, Any]) -> None:
        """Log epoch scalars and periodic 10-class reconstruction grid to TensorBoard."""
        if not self.enabled or self.writer is None:
            return

        epoch = int(event["epoch"])
        epochs = int(event["epochs"])
        latent_dim = max(1, int(event.get("latent_dim") or 1))
        active_units = int(event["active_units"])

        self.writer.add_scalar("loss/train", float(event["train_loss"]), global_step=epoch)
        self.writer.add_scalar("loss/val_mse", float(event["val_mse"]), global_step=epoch)
        self.writer.add_scalar("loss/best_val_mse", float(event["best_val_mse"]), global_step=epoch)
        self.writer.add_scalar("latent/active_units", active_units, global_step=epoch)
        self.writer.add_scalar(
            "latent/active_unit_ratio",
            float(active_units) / float(latent_dim),
            global_step=epoch,
        )
        self.writer.add_scalar("system/peak_gpu_mb", float(event["peak_gpu_mb"]), global_step=epoch)

        if epoch == 1 or (epoch % self.recon_every == 0) or epoch >= epochs:
            model = event.get("model")
            val_loader = event.get("val_loader")
            device = event.get("device")
            if model is not None and val_loader is not None and device is not None:
                from src.engine.ae_trainer import _build_10class_recon_grid_image

                was_training = bool(model.training)
                try:
                    grid_img = _build_10class_recon_grid_image(
                        model=model,
                        npz_data=event.get("npz_data"),
                        val_loader=val_loader,
                        device=device,
                    )
                    img_hwc = np.asarray(grid_img, dtype=np.uint8)
                    img_chw = np.transpose(img_hwc, (2, 0, 1))
                    self.writer.add_image("recon/val_10class", img_chw, global_step=epoch)
                finally:
                    if was_training:
                        model.train()

        self.writer.flush()

    def close(self) -> None:
        """Flush and close the underlying SummaryWriter if open."""
        if self.writer is not None:
            try:
                self.writer.close()
            finally:
                self.writer = None
                self.enabled = False
