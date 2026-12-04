"""Base module hierarchy: pure MadGanBlock, trainable MadGanModule facade, and capability bases."""

from __future__ import annotations

import copy
import inspect
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn

from madgan.core.display import DisplayTable, RichText
from madgan.core.io import atomic_write_file
from madgan.core.serialization import SerializableMixin, _import_class
from madgan.core.types import LatentOutput, StepOutput

if TYPE_CHECKING:
    from madgan.core.types import RunResult
    from madgan.metrics.base import Metric


class MadGanBlock(nn.Module, SerializableMixin):
    """Pure structural PyTorch building block (no training/evaluation facade)."""


class MadGanModule(nn.Module, SerializableMixin):
    """Base class for complete trainable models with stateless Trainer delegation."""

    manual_optimization: bool = False
    input_modality: str = "image"

    def num_parameters(self, trainable_only: bool = False) -> int:
        """Count total or trainable parameters in this module."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def summary(self, input_size: tuple[int, ...] | None = None) -> RichText:
        """Return a readable architecture & parameter summary table."""
        shapes: dict[str, str] = {}
        hooks: list[Any] = []
        was_training = bool(self.training)

        if input_size is not None:
            def _make_hook(mod_name: str):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    if isinstance(out, torch.Tensor):
                        shapes[mod_name] = str(tuple(out.shape))
                    elif isinstance(out, LatentOutput):
                        shapes[mod_name] = f"LatentOutput(z={tuple(out.z.shape)})"
                    elif isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
                        shapes[mod_name] = str(tuple(out[0].shape))
                return _hook

            for name, mod in self.named_modules():
                if name:
                    hooks.append(mod.register_forward_hook(_make_hook(name)))

            try:
                self.eval()
                first_param = next(self.parameters(), None)
                dev = first_param.device if first_param is not None else torch.device("cpu")
                dummy = torch.zeros((1, *input_size), device=dev)
                with torch.no_grad():
                    self(dummy)
            finally:
                for h in hooks:
                    h.remove()
                self.train(was_training)

        lines = [
            f"{type(self).__name__} Summary",
            "-" * 78,
            f"{'Module':<30} {'Type':<22} {'Params':>12} {'Trainable':>11}"
            + (f" {'Output':>18}" if input_size is not None else ""),
            "-" * 78,
        ]
        rows: list[dict[str, Any]] = []
        for name, mod in self.named_children():
            total_p = sum(p.numel() for p in mod.parameters())
            train_p = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            tr_label = "yes" if train_p == total_p and total_p > 0 else ("frozen" if train_p == 0 and total_p > 0 else "partial")
            row = f"{name:<30} {type(mod).__name__:<22} {total_p:>12,} {tr_label:>11}"
            row_dict: dict[str, Any] = {
                "module": name,
                "type": type(mod).__name__,
                "params": total_p,
                "trainable": tr_label,
            }
            if input_size is not None:
                out_str = shapes.get(name, "-")
                row += f" {out_str:>18}"
                row_dict["output"] = out_str
            lines.append(row)
            rows.append(row_dict)

        total_all = self.num_parameters(trainable_only=False)
        train_all = self.num_parameters(trainable_only=True)
        footnote = f"Total params: {total_all:,} | Trainable: {train_all:,} | Non-trainable: {total_all - train_all:,}"
        lines.extend(
            [
                "-" * 78,
                footnote,
            ]
        )
        cols: list[tuple[str, str]] = [
            ("module", "Module"),
            ("type", "Type"),
            ("params", "Params"),
            ("trainable", "Trainable"),
        ]
        if input_size is not None:
            cols.append(("output", "Output"))
        table = DisplayTable(
            rows,
            columns=cols,
            title=f"{type(self).__name__} Summary",
            footnote=footnote,
            formatters={"params": lambda v: f"{int(v):,}"},
        )
        return RichText("\n".join(lines), html_obj=table)

    def save_checkpoint(
        self,
        path: str | Path,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically save self-describing model weights and config."""
        target = Path(path)
        cls = type(self)
        payload = {
            "model_class": f"{cls.__module__}.{cls.__qualname__}",
            "model_config": self.get_config(),
            "model_state_dict": self.state_dict(),
            "extra": dict(extra) if extra is not None else {},
        }

        def _write(tmp_path: Path) -> None:
            with tmp_path.open("wb") as f:
                torch.save(payload, f)

        atomic_write_file(target, _write)
        return target

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> MadGanModule:
        """Reload a self-describing checkpoint created by ``save_checkpoint``."""
        try:
            ckpt = torch.load(str(path), map_location=map_location, weights_only=False)
        except TypeError:
            ckpt = torch.load(str(path), map_location=map_location)

        if "model_config" not in ckpt:
            raise KeyError(f"Checkpoint {path} is missing 'model_config'.")

        target_cls: type[Any] = cls
        if inspect.isabstract(cls) or cls in (MadGanModule, BaseAutoencoder, BaseClassifier):
            class_path = ckpt.get("model_class")
            if not class_path:
                raise KeyError(
                    f"Checkpoint {path} is missing 'model_class' required by {cls.__name__}.load_checkpoint()."
                )
            target_cls = _import_class(str(class_path))

        cfg = copy.deepcopy(ckpt["model_config"])
        if "pretrained" in cfg:
            cfg["pretrained"] = False
        model = target_cls.from_config(cfg)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        return model

    def default_fit_config(self) -> dict[str, Any]:
        """Default training budget used when neither ``max_epochs`` nor ``max_steps`` is given."""
        return {"max_epochs": 40, "eval_every_epochs": 1}

    def configure_optimizers(self) -> Any:
        """Return default optimizer(s) for this model."""
        return torch.optim.AdamW(
            [p for p in self.parameters() if p.requires_grad],
            lr=1e-3,
        )

    def configure_metrics(self) -> dict[str, Metric]:
        """Return fresh stateful validation/test metrics for this model."""
        return {}

    def training_step(self, batch: Any, state: Any) -> StepOutput:
        raise NotImplementedError(f"{type(self).__name__} must implement training_step().")

    def validation_step(self, batch: Any, state: Any) -> StepOutput:
        raise NotImplementedError(f"{type(self).__name__} must implement validation_step().")

    def fit(
        self,
        data: Any,
        *,
        max_epochs: int | None = None,
        max_steps: int | None = None,
        eval_every_epochs: int | None = None,
        eval_every_steps: int | None = None,
        optimizer: Any | None = None,
        loss: Any | None = None,
        scheduler: Any | None = None,
        callbacks: list[Any] | None = None,
        run_dir: str | Path | None = None,
        device: str | torch.device = "auto",
        **trainer_kwargs: Any,
    ) -> RunResult:
        """Stateless facade delegating training to ``madgan.engine.trainer.Trainer``."""
        try:
            from madgan.engine.trainer import Trainer
        except ImportError as exc:
            raise NotImplementedError(
                "Trainer engine is not available yet (implemented in Phase 3)."
            ) from exc

        trainer = Trainer(
            max_epochs=max_epochs,
            max_steps=max_steps,
            eval_every_epochs=eval_every_epochs,
            eval_every_steps=eval_every_steps,
            optimizer=optimizer,
            loss=loss,
            scheduler=scheduler,
            callbacks=callbacks,
            run_dir=run_dir,
            device=device,
            **trainer_kwargs,
        )
        return trainer.fit(self, data)

    def evaluate(
        self,
        data: Any,
        split: str = "val",
        *,
        allow_test: bool = False,
        device: str | torch.device = "auto",
        **trainer_kwargs: Any,
    ) -> dict[str, Any]:
        """Stateless facade delegating evaluation to ``madgan.engine.trainer.Trainer``."""
        try:
            from madgan.engine.trainer import Trainer
        except ImportError as exc:
            raise NotImplementedError(
                "Trainer engine is not available yet (implemented in Phase 3)."
            ) from exc

        trainer = Trainer(device=device, **trainer_kwargs)
        return trainer.evaluate(self, data, split=split, allow_test=allow_test)


class BaseAutoencoder(MadGanModule, ABC):
    """Thin abstract capability base for AE, future VAE, and future VAE-GAN."""

    def default_fit_config(self) -> dict[str, Any]:
        return {"max_epochs": 40, "eval_every_epochs": 1}

    @abstractmethod
    def encode(self, x: torch.Tensor) -> LatentOutput:
        """Encode ``x`` into a ``LatentOutput`` containing ``z`` (and optional ``mu``/``logvar``)."""

    @abstractmethod
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vector ``z`` back into an image in ``[0, 1]``."""

    @abstractmethod
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return deterministic latent representation (``z`` for AE, ``mu`` for VAE)."""

    def forward(self, x: torch.Tensor) -> LatentOutput:
        enc_out = self.encode(x)
        x_recon = self.decode(enc_out.z)
        return LatentOutput(
            z=enc_out.z,
            mu=enc_out.mu,
            logvar=enc_out.logvar,
            x_recon=x_recon,
        )

    def preview_reconstructions(
        self,
        data: Any,
        *,
        split: str = "val",
        allow_test: bool = False,
        seed: int | None = None,
        class_names: Any = None,
        device: str | torch.device = "auto",
        figsize: tuple[float, float] | None = None,
        save_path: str | Path | None = None,
        show: bool = True,
    ) -> Any:
        """Display or save a 2-row comparison of Original vs. Reconstructed images."""
        from madgan.data.viz import preview_reconstructions as _preview_reconstructions

        return _preview_reconstructions(
            self,
            data,
            split=split,
            allow_test=allow_test,
            seed=seed,
            class_names=class_names,
            device=device,
            figsize=figsize,
            save_path=save_path,
            show=show,
        )


class BaseClassifier(MadGanModule):
    """Capability base for image classifiers and frozen latent probes."""

    def default_fit_config(self) -> dict[str, Any]:
        return {"max_steps": 4000, "eval_every_steps": 100}

    def configure_optimizers(self) -> torch.optim.Optimizer:
        params = [p for p in self.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

    def configure_metrics(self) -> dict[str, Metric]:
        from madgan.metrics.classification import ClassificationMetrics

        num_classes = int(getattr(self, "num_classes", 10))
        return {"classification": ClassificationMetrics(num_classes=num_classes)}

    def training_step(self, batch: Any, state: Any) -> StepOutput:
        xb, yb = batch
        logits = self(xb)
        loss_fn = getattr(state, "_loss_fn", None) if state is not None else None
        if loss_fn is not None:
            res = loss_fn(logits, yb)
            loss = res["loss"] if isinstance(res, dict) else res
        else:
            loss = nn.functional.cross_entropy(logits, yb)
        return StepOutput(loss=loss, metrics={"train_loss": float(loss.detach().item())})

    def validation_step(self, batch: Any, state: Any) -> StepOutput:
        xb, yb = batch
        logits = self(xb)
        loss_fn = getattr(state, "_loss_fn", None) if state is not None else None
        if loss_fn is not None:
            res = loss_fn(logits, yb)
            loss = res["loss"] if isinstance(res, dict) else res
        else:
            loss = nn.functional.cross_entropy(logits, yb)
        return StepOutput(
            loss=loss,
            metrics={"val_loss": float(loss.detach().item())},
            artifacts={"logits": logits.detach(), "targets": yb.detach()},
        )

    @torch.no_grad()
    def predict_proba(
        self,
        x_or_loader: torch.Tensor | np.ndarray | Any,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        """Return class probabilities for a tensor, NumPy array, or DataLoader."""
        was_training = bool(self.training)
        first_param = next(self.parameters(), None)
        target_dev = (
            torch.device(device)
            if device is not None
            else (first_param.device if first_param is not None else torch.device("cpu"))
        )
        self.eval()
        try:
            if isinstance(x_or_loader, (torch.Tensor, np.ndarray)):
                x_t = (
                    x_or_loader
                    if isinstance(x_or_loader, torch.Tensor)
                    else torch.from_numpy(np.asarray(x_or_loader, dtype=np.float32))
                )
                logits = self(x_t.to(target_dev))
                return torch.softmax(logits, dim=-1).cpu()

            probs: list[torch.Tensor] = []
            for batch in x_or_loader:
                xb = batch[0] if isinstance(batch, (tuple, list)) else batch
                logits = self(xb.to(target_dev))
                probs.append(torch.softmax(logits, dim=-1).cpu())
            return torch.cat(probs, dim=0)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def predict(
        self,
        x_or_loader: torch.Tensor | np.ndarray | Any,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        """Return predicted integer class labels for a tensor, array, or DataLoader."""
        probs = self.predict_proba(x_or_loader, device=device)
        return probs.argmax(dim=-1)


__all__ = ["BaseAutoencoder", "BaseClassifier", "MadGanBlock", "MadGanModule"]
