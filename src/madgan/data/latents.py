"""Latent-feature standardization and split-safe DataModule for frozen probes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from madgan.data.dataset import seed_worker


class LatentScaler:
    """Standardize latent vectors using statistics fitted strictly on TRAIN."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self.mean_ is not None and self.std_ is not None

    def fit(self, z_train: np.ndarray) -> LatentScaler:
        arr = np.asarray(z_train, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"z_train must be non-empty 2D array, got shape={arr.shape}.")
        self.mean_ = arr.mean(axis=0).astype(np.float32)
        self.std_ = (arr.std(axis=0) + self.eps).astype(np.float32)
        return self

    def transform(self, z: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("LatentScaler is not fitted yet. Call fit(z_train) first.")
        assert self.mean_ is not None and self.std_ is not None
        arr = np.asarray(z, dtype=np.float32)
        return ((arr - self.mean_[None, :]) / self.std_[None, :]).astype(np.float32)

    def fit_transform(self, z_train: np.ndarray) -> np.ndarray:
        return self.fit(z_train).transform(z_train)

    def state_dict(self) -> dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("Cannot export state_dict of an unfitted LatentScaler.")
        assert self.mean_ is not None and self.std_ is not None
        return {
            "mean": [float(v) for v in self.mean_],
            "std": [float(v) for v in self.std_],
            "eps": float(self.eps),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> LatentScaler:
        scaler = cls(eps=float(state.get("eps", 1e-6)))
        scaler.mean_ = np.asarray(state["mean"], dtype=np.float32)
        scaler.std_ = np.asarray(state["std"], dtype=np.float32)
        return scaler


class LatentDataModule:
    """Split-safe DataModule serving frozen latent representations with TRAIN-only scaling."""

    def __init__(
        self,
        source: str | Path | dict[str, np.ndarray],
        *,
        batch_size: int = 256,
        label_fraction: float = 1.0,
        seed: int = 47,
        standardize: bool = True,
        eval_batch_size: int = 512,
    ) -> None:
        if float(label_fraction) not in (1.0, 0.1):
            raise ValueError(
                f"label_fraction must be 1.0 or 0.1, got {label_fraction!r}"
            )
        self.source = source
        self.batch_size = int(batch_size)
        self.label_fraction = float(label_fraction)
        self.seed = int(seed)
        self.standardize = bool(standardize)
        self.eval_batch_size = int(eval_batch_size)
        self.scaler = LatentScaler()

        self._raw: dict[str, np.ndarray] | None = None
        self._latent_dim: int | None = None

    def setup(self) -> LatentDataModule:
        if self._raw is not None:
            return self

        if isinstance(self.source, dict):
            raw = {k: np.asarray(v) for k, v in self.source.items()}
        else:
            path = Path(self.source).expanduser().resolve()
            if not path.exists():
                raise FileNotFoundError(f"Latents archive not found: {path}")
            with np.load(path) as data:
                raw = {k: data[k] for k in data.files}

        z_tr = raw["z_train"] if self.label_fraction == 1.0 else raw["z_train_10pct"]
        self._latent_dim = int(z_tr.shape[1])
        if self.standardize:
            self.scaler.fit(z_tr)
        self._raw = raw
        return self

    @property
    def latent_dim(self) -> int:
        self.setup()
        assert self._latent_dim is not None
        return self._latent_dim

    def _transform(self, z: np.ndarray) -> np.ndarray:
        if self.standardize:
            return self.scaler.transform(z)
        return np.asarray(z, dtype=np.float32)

    def train_loader(self, seed: int | None = None) -> DataLoader:
        self.setup()
        assert self._raw is not None
        if self.label_fraction == 1.0:
            z_tr, y_tr = self._raw["z_train"], self._raw["y_train"]
        else:
            z_tr, y_tr = self._raw["z_train_10pct"], self._raw["y_train_10pct"]

        z_arr = self._transform(z_tr)
        y_arr = np.asarray(y_tr, dtype=np.int64)
        gen = torch.Generator().manual_seed(int(self.seed if seed is None else seed))
        return DataLoader(
            TensorDataset(torch.from_numpy(z_arr), torch.from_numpy(y_arr)),
            batch_size=self.batch_size,
            shuffle=True,
            worker_init_fn=seed_worker,
            generator=gen,
        )

    def val_loader(self) -> DataLoader:
        self.setup()
        assert self._raw is not None
        z_arr = self._transform(self._raw["z_val"])
        y_arr = np.asarray(self._raw["y_val"], dtype=np.int64)
        return DataLoader(
            TensorDataset(torch.from_numpy(z_arr), torch.from_numpy(y_arr)),
            batch_size=self.eval_batch_size,
            shuffle=False,
        )

    def test_loader(self, *, allow_test: bool = False) -> DataLoader:
        if not allow_test:
            raise PermissionError(
                "TEST split access is guarded to prevent data leakage. "
                "Pass allow_test=True only for final one-shot TEST evaluation."
            )
        self.setup()
        assert self._raw is not None
        z_arr = self._transform(self._raw["z_test"])
        y_arr = np.asarray(self._raw["y_test"], dtype=np.int64)
        return DataLoader(
            TensorDataset(torch.from_numpy(z_arr), torch.from_numpy(y_arr)),
            batch_size=self.eval_batch_size,
            shuffle=False,
        )


__all__ = ["LatentDataModule", "LatentScaler"]
