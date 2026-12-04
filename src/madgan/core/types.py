"""Typed state and output containers shared across models, engine, and experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class LatentOutput:
    """Structured representation/autoencoder output returned by ``encode`` and ``forward``."""

    z: Any
    mu: Any | None = None
    logvar: Any | None = None
    x_recon: Any | None = None


@dataclass
class StepOutput:
    """Standard per-step output returned by ``training_step`` and ``validation_step``."""

    loss: Any
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainState:
    """Mutable training loop state passed to hooks and callbacks."""

    epoch: int = 0
    global_step: int = 0
    best_metric: float = float("inf")
    monitor_name: str = "val_loss"
    monitor_mode: str = "min"
    no_improve_evals: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    total_train_time_sec: float = 0.0
    peak_gpu_bytes: int = 0
    stop_training: bool = False
    optimizers: dict[str, Any] = field(default_factory=dict)
    schedulers: dict[str, Any] = field(default_factory=dict)
    eval_artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    """Summary object returned by ``Trainer.fit``, ``model.fit``, ``mg.run``, and ``mg.finish``."""

    run_id: str
    status: str
    metrics: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    checkpoint_path: str | None = None
    checkpoint_sha256: str | None = None
    run_record_path: str | None = None
    artifacts_dir: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)

    def _to_display_table(self) -> Any:
        from madgan.core.display import DisplayTable

        rows: list[dict[str, Any]] = [
            {"field": "run_id", "value": self.run_id},
            {"field": "status", "value": self.status},
        ]
        summary = self.summary or {}
        if "epochs_completed" in summary:
            rows.append({"field": "epochs_completed", "value": summary["epochs_completed"]})
        if "steps_completed" in summary:
            rows.append({"field": "steps_completed", "value": summary["steps_completed"]})
        if "total_train_time_sec" in summary:
            rows.append({"field": "train_time_sec", "value": summary["total_train_time_sec"]})

        for key, val in self.metrics.items():
            if key == "confusion_matrix":
                continue
            rows.append({"field": key, "value": val})

        if self.checkpoint_path:
            rows.append({"field": "checkpoint_path", "value": self.checkpoint_path})
        if self.checkpoint_sha256:
            rows.append({"field": "sha256", "value": str(self.checkpoint_sha256)[:12]})

        return DisplayTable(
            rows,
            columns=[("field", "Property"), ("value", "Value")],
            title=f"RunResult — {self.run_id}",
        )

    def _repr_html_(self) -> str:
        return self._to_display_table()._repr_html_()

    def __str__(self) -> str:
        return str(self._to_display_table())

    def plot(
        self,
        *,
        val_key: str | None = None,
        title: str | None = None,
        figsize: tuple[float, float] | None = None,
        save_path: str | Path | None = None,
        show: bool = True,
    ) -> Any:
        """Plot training & validation curves (plus Active Units if logged) from ``history``."""
        if not self.history:
            raise ValueError(f"RunResult '{self.run_id}' has no recorded history to plot.")

        import matplotlib.pyplot as plt

        from madgan.core.io import atomic_write_file
        from madgan.data.viz import _is_notebook_environment

        hist = self.history
        epochs_unique = {r.get("epoch") for r in hist if "epoch" in r}
        use_steps = len(hist) > 1 and len(epochs_unique) < len(hist) and "global_step" in hist[0]
        x_key = "global_step" if use_steps else "epoch"
        x_label = "Step" if use_steps else "Epoch"
        xs = [r.get(x_key, i + 1) for i, r in enumerate(hist)]

        resolved_val = val_key
        if resolved_val is None:
            for cand in ("val_neg_elbo_beta1", "val_mse", "val_macro_f1", "val_top1_acc", "val_loss"):
                if any(cand in r for r in hist):
                    resolved_val = cand
                    break

        has_active = any("active_units" in r for r in hist)
        has_kl = any("val_kl" in r or "train_kl" in r for r in hist)
        latent_dim = self.metrics.get("latent_dim") or (self.summary or {}).get("latent_dim")
        if has_active and not latent_dim:
            for r in reversed(hist):
                if r.get("latent_dim"):
                    latent_dim = r["latent_dim"]
                    break
        show_active_panel = bool(has_active and latent_dim)

        ncols = 1 + int(has_kl) + int(show_active_panel)
        default_w = {1: 6.8, 2: 11.0, 3: 14.5}[ncols]
        fig, axes = plt.subplots(
            1,
            ncols,
            figsize=figsize or (default_w, 4.0),
            squeeze=False,
        )
        ax_main = axes[0, 0]

        tr_pts = [(x, r["train_loss"]) for x, r in zip(xs, hist) if "train_loss" in r]
        if tr_pts:
            ax_main.plot(
                [p[0] for p in tr_pts],
                [p[1] for p in tr_pts],
                label="train_loss",
                marker="o",
                markersize=4,
            )
        if resolved_val is not None:
            va_pts = [(x, r[resolved_val]) for x, r in zip(xs, hist) if resolved_val in r]
            if va_pts:
                ax_main.plot(
                    [p[0] for p in va_pts],
                    [p[1] for p in va_pts],
                    label=resolved_val,
                    marker="s",
                    markersize=4,
                )

        ax_main.set_xlabel(x_label)
        ax_main.set_ylabel("Value")
        ax_main.set_title(title or f"Training Curves — {self.run_id}")
        ax_main.grid(True, alpha=0.3)
        if ax_main.get_legend_handles_labels()[0]:
            ax_main.legend()

        next_col = 1
        if has_kl:
            ax_kl = axes[0, next_col]
            next_col += 1
            tr_kl = [(x, r["train_kl"]) for x, r in zip(xs, hist) if "train_kl" in r]
            va_kl = [(x, r["val_kl"]) for x, r in zip(xs, hist) if "val_kl" in r]
            if tr_kl:
                ax_kl.plot(
                    [p[0] for p in tr_kl],
                    [p[1] for p in tr_kl],
                    label="train_kl",
                    marker="o",
                    markersize=4,
                )
            if va_kl:
                ax_kl.plot(
                    [p[0] for p in va_kl],
                    [p[1] for p in va_kl],
                    label="val_kl",
                    marker="s",
                    markersize=4,
                )
            ax_kl.set_xlabel(x_label)
            ax_kl.set_ylabel("KL Divergence")
            ax_kl.set_title("KL Divergence")
            ax_kl.grid(True, alpha=0.3)
            if ax_kl.get_legend_handles_labels()[0]:
                ax_kl.legend()

        if show_active_panel:
            ax_act = axes[0, next_col]
            act_pts = [
                (x, 100.0 * float(r["active_units"]) / float(latent_dim))
                for x, r in zip(xs, hist)
                if "active_units" in r
            ]
            ax_act.plot(
                [p[0] for p in act_pts],
                [p[1] for p in act_pts],
                color="#059669",
                marker="o",
                markersize=4,
                label=f"{int(hist[-1]['active_units'])}/{int(latent_dim)} active",
            )
            ax_act.set_xlabel(x_label)
            ax_act.set_ylabel("Active Units (%)")
            ax_act.set_ylim(0, 105)
            ax_act.set_title("Active Latent Units (var > 0.01)")
            ax_act.grid(True, alpha=0.3)
            ax_act.legend(loc="lower right")

        fig.tight_layout()

        if save_path is not None:
            atomic_write_file(
                save_path,
                lambda tmp: fig.savefig(tmp, format="PNG", dpi=150, bbox_inches="tight"),
            )

        if show:
            if _is_notebook_environment():
                from IPython.display import display

                display(fig)
                plt.close(fig)
            else:
                plt.show()
                plt.close(fig)
            return None

        return fig


__all__ = ["LatentOutput", "RunResult", "StepOutput", "TrainState"]
