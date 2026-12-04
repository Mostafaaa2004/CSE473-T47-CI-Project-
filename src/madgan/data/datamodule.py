"""Split-safe DataModule wrapping ImageNet-10 splits, session caching, and M2 synthetic mixing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from madgan.core.display import DisplayTable
from madgan.core.serialization import SerializableMixin
from madgan.data.dataset import (
    ImageNet10Dataset,
    build_train_augmentation,
    ensure_local_npz,
    get_one_val_index_per_class,
    load_npz_dataset,
    seed_worker,
    uint8_hwc_to_float_chw,
)
from madgan.data.preprocessing.splits import verify_splits


class ImageNet10DataModule(SerializableMixin):
    """Split-safe PyTorch DataModule with ``TEST`` guarding, caching, and synthetic mixing."""

    def __init__(
        self,
        archive_path: str | Path | dict[str, np.ndarray],
        *,
        batch_size: int = 128,
        label_fraction: float = 1.0,
        augment_train: bool = False,
        seed: int = 47,
        num_workers: int = 2,
        local_cache_path: str | Path | None = None,
        cache: bool = True,
        augmentation_cfg: dict[str, Any] | None = None,
        synthetic_images: np.ndarray | None = None,
        synthetic_labels: np.ndarray | None = None,
        synthetic_ratio: float = 0.0,
        num_classes: int = 10,
    ) -> None:
        if float(label_fraction) not in (1.0, 0.1):
            raise ValueError(
                f"label_fraction must be 1.0 or 0.1, got {label_fraction!r}"
            )
        if float(synthetic_ratio) < 0.0:
            raise ValueError(f"synthetic_ratio must be >= 0.0, got {synthetic_ratio!r}")

        self.archive_path = archive_path
        self.batch_size = int(batch_size)
        self.label_fraction = float(label_fraction)
        self.augment_train = bool(augment_train)
        self.seed = int(seed)
        self.num_workers = int(num_workers)
        self.local_cache_path = local_cache_path
        self.cache = bool(cache)
        self.augmentation_cfg = augmentation_cfg
        self.synthetic_images = synthetic_images
        self.synthetic_labels = synthetic_labels
        self.synthetic_ratio = float(synthetic_ratio)
        self.num_classes = int(num_classes)

        self._npz_data: dict[str, np.ndarray] | None = None

    def get_config(self) -> dict[str, Any]:
        """Return a JSON-serializable config (rejecting non-serializable in-memory arrays)."""
        if isinstance(self.archive_path, dict):
            raise TypeError(
                "Cannot serialize ImageNet10DataModule constructed from an in-memory dict."
            )
        return {
            "archive_path": str(self.archive_path),
            "batch_size": self.batch_size,
            "label_fraction": self.label_fraction,
            "augment_train": self.augment_train,
            "seed": self.seed,
            "num_workers": self.num_workers,
            "local_cache_path": str(self.local_cache_path)
            if self.local_cache_path is not None
            else None,
            "cache": self.cache,
            "augmentation_cfg": self.augmentation_cfg,
            "synthetic_ratio": self.synthetic_ratio,
            "num_classes": self.num_classes,
        }

    def setup(self) -> ImageNet10DataModule:
        """Load dataset splits into RAM (if needed) and verify split disjointness."""
        if self._npz_data is not None:
            return self

        if isinstance(self.archive_path, dict):
            data = self.archive_path
        else:
            path = Path(self.archive_path)
            if self.local_cache_path is not None:
                path = ensure_local_npz(path, local_path=self.local_cache_path)
            data = load_npz_dataset(path, cache=self.cache)

        verify_splits(
            data["train_idx"],
            data["val_idx"],
            data["test_idx"],
            data["train_10pct_idx"],
        )
        self._npz_data = data
        return self

    @property
    def npz_data(self) -> dict[str, np.ndarray]:
        self.setup()
        assert self._npz_data is not None
        return self._npz_data

    def _build_train_arrays_and_indices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        data = self.npz_data
        real_idx = (
            np.asarray(data["train_idx"], dtype=np.int64)
            if self.label_fraction == 1.0
            else np.asarray(data["train_10pct_idx"], dtype=np.int64)
        )
        images = data["images"]
        labels = data["labels"]

        if self.synthetic_ratio <= 0.0:
            return images, labels, real_idx

        if self.synthetic_images is None or self.synthetic_labels is None:
            raise ValueError(
                "synthetic_images and synthetic_labels are required when synthetic_ratio > 0."
            )
        syn_imgs = np.asarray(self.synthetic_images, dtype=np.uint8)
        syn_lbls = np.asarray(self.synthetic_labels, dtype=np.int64)
        if len(syn_imgs) != len(syn_lbls):
            raise ValueError(
                f"Mismatched synthetic_images ({len(syn_imgs)}) and synthetic_labels ({len(syn_lbls)})."
            )

        selected_syn_positions: list[int] = []
        real_lbls = labels[real_idx]
        for cls_id in range(self.num_classes):
            n_real_c = int(np.sum(real_lbls == cls_id))
            n_take = int(round(n_real_c * self.synthetic_ratio))
            if n_take <= 0:
                continue
            cls_syn_pos = np.where(syn_lbls == cls_id)[0]
            if len(cls_syn_pos) < n_take:
                raise ValueError(
                    f"Insufficient synthetic samples for class {cls_id}: "
                    f"need {n_take}, found {len(cls_syn_pos)}."
                )
            selected_syn_positions.extend(cls_syn_pos[:n_take].tolist())

        if not selected_syn_positions:
            return images, labels, real_idx

        chosen_syn = np.asarray(selected_syn_positions, dtype=np.int64)
        real_imgs_subset = images[real_idx]
        real_lbls_subset = labels[real_idx]
        combined_imgs = np.concatenate([real_imgs_subset, syn_imgs[chosen_syn]], axis=0)
        combined_lbls = np.concatenate([real_lbls_subset, syn_lbls[chosen_syn]], axis=0)
        combined_idx = np.arange(len(combined_lbls), dtype=np.int64)
        return combined_imgs, combined_lbls, combined_idx

    def train_loader(self, seed: int | None = None) -> DataLoader:
        """Return the seeded TRAIN DataLoader (respecting ``label_fraction`` and synthetic mixing)."""
        images, labels, train_idx = self._build_train_arrays_and_indices()
        transform = (
            build_train_augmentation(self.augmentation_cfg) if self.augment_train else None
        )
        ds = ImageNet10Dataset(images, labels, train_idx, transform=transform)
        gen = torch.Generator()
        gen.manual_seed(int(self.seed if seed is None else seed))
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker,
            generator=gen,
        )

    def val_loader(self) -> DataLoader:
        """Return the clean, un-augmented VAL DataLoader."""
        data = self.npz_data
        ds = ImageNet10Dataset(data["images"], data["labels"], data["val_idx"], transform=None)
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def test_loader(self, *, allow_test: bool = False) -> DataLoader:
        """Return the TEST DataLoader only when ``allow_test=True`` is explicitly passed."""
        if not allow_test:
            raise PermissionError(
                "TEST split access is guarded to prevent data leakage. "
                "Pass allow_test=True only for final one-shot TEST evaluation."
            )
        data = self.npz_data
        ds = ImageNet10Dataset(data["images"], data["labels"], data["test_idx"], transform=None)
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def val_class_grid_batch(self, num_classes: int | None = None) -> torch.Tensor:
        """Return a deterministic ``[C, 3, H, W]`` clean VAL tensor (one image per class)."""
        n_cls = int(self.num_classes if num_classes is None else num_classes)
        data = self.npz_data
        indices = get_one_val_index_per_class(data, num_classes=n_cls)
        imgs_np = np.stack(
            [uint8_hwc_to_float_chw(data["images"][int(i)]) for i in indices], axis=0
        )
        return torch.from_numpy(imgs_np)

    def preview(
        self,
        *,
        split: str = "train",
        samples_per_class: int = 1,
        allow_test: bool = False,
        seed: int | None = None,
        class_names: Mapping[int, str] | Sequence[str] | None = None,
        figsize: tuple[float, float] | None = None,
        save_path: str | Path | None = None,
        show: bool = True,
    ) -> Any:
        """Display or save a split-safe grid showing samples from every class."""
        from madgan.data.viz import preview as _preview

        return _preview(
            self,
            split=split,
            samples_per_class=samples_per_class,
            allow_test=allow_test,
            seed=seed,
            class_names=class_names,
            figsize=figsize,
            save_path=save_path,
            show=show,
        )

    def describe(self, *, per_class: bool = False) -> DisplayTable:
        """Return a clean summary table describing dataset configuration and loaded splits."""
        source = "in-memory dict" if isinstance(self.archive_path, dict) else str(self.archive_path)
        rows: list[dict[str, Any]] = [{"field": "Source", "value": source}]
        subtables: list[DisplayTable] = []

        if self._npz_data is None:
            rows.append({"field": "Status", "value": "not loaded (call .setup())"})
        else:
            data = self._npz_data
            rows.append(
                {
                    "field": "Splits",
                    "value": (
                        f"TRAIN={len(data['train_idx']):,} | "
                        f"TRAIN_10%={len(data['train_10pct_idx']):,} | "
                        f"VAL={len(data['val_idx']):,} | "
                        f"TEST={len(data['test_idx']):,} (locked)"
                    ),
                }
            )
            images = data["images"]
            if isinstance(images, np.ndarray) and images.ndim >= 3 and np.issubdtype(images.dtype, np.number):
                h, w = int(images.shape[1]), int(images.shape[2])
                c = int(images.shape[3]) if images.ndim >= 4 else 1
                rows.append({"field": "Image Shape", "value": f"{h}x{w}x{c} {images.dtype}"})
                val_b = min(self.batch_size, len(data["val_idx"]))
                rows.append(
                    {
                        "field": "Tensor Batch",
                        "value": f"({val_b}, 3, {h}, {w}), float32, [0.00, 1.00]",
                    }
                )
            else:
                rows.append({"field": "Image Storage", "value": f"encoded bytes ({len(images):,} items)"})

            if per_class:
                from madgan.data.viz import _resolve_class_names

                labels = np.asarray(data["labels"], dtype=np.int64)
                tr_lbls = labels[np.asarray(data["train_idx"], dtype=np.int64)]
                va_lbls = labels[np.asarray(data["val_idx"], dtype=np.int64)]
                te_lbls = labels[np.asarray(data["test_idx"], dtype=np.int64)]
                t10_lbls = labels[np.asarray(data["train_10pct_idx"], dtype=np.int64)]
                class_ids = list(range(self.num_classes))
                class_map = _resolve_class_names(None, class_ids)

                class_rows: list[dict[str, Any]] = []
                for cls_id in class_ids:
                    n_tr = int(np.sum(tr_lbls == cls_id))
                    n_va = int(np.sum(va_lbls == cls_id))
                    n_te = int(np.sum(te_lbls == cls_id))
                    n_10 = int(np.sum(t10_lbls == cls_id))
                    class_rows.append(
                        {
                            "label": cls_id,
                            "class_name": class_map.get(cls_id, f"class_{cls_id}"),
                            "train": n_tr,
                            "val": n_va,
                            "test": n_te,
                            "train_10pct": n_10,
                            "total": n_tr + n_va + n_te,
                        }
                    )
                class_rows.append(
                    {
                        "label": "—",
                        "class_name": "TOTAL",
                        "train": sum(r["train"] for r in class_rows),
                        "val": sum(r["val"] for r in class_rows),
                        "test": sum(r["test"] for r in class_rows),
                        "train_10pct": sum(r["train_10pct"] for r in class_rows),
                        "total": sum(r["total"] for r in class_rows),
                    }
                )
                count_fmt = {
                    col: (lambda v: f"{int(v):,}" if isinstance(v, int) else str(v))
                    for col in ("train", "val", "test", "train_10pct", "total")
                }
                subtables.append(
                    DisplayTable(
                        class_rows,
                        columns=[
                            ("label", "Label"),
                            ("class_name", "Class"),
                            ("train", "Train"),
                            ("val", "Val"),
                            ("test", "Test"),
                            ("train_10pct", "Train 10%"),
                            ("total", "Total"),
                        ],
                        title="Per-Class Split Counts",
                        formatters=count_fmt,
                        highlight_row=lambda r: r.get("class_name") == "TOTAL",
                    )
                )

        rows.extend(
            [
                {"field": "Batch Size", "value": self.batch_size},
                {"field": "Label Fraction", "value": f"{int(round(self.label_fraction * 100))}%"},
                {"field": "Augment Train", "value": self.augment_train},
                {"field": "Seed", "value": self.seed},
                {"field": "Classes", "value": self.num_classes},
            ]
        )
        return DisplayTable(
            rows,
            columns=[("field", "Property"), ("value", "Value")],
            title="ImageNet10DataModule",
            subtables=subtables,
        )

    def _repr_html_(self) -> str:
        return self.describe()._repr_html_()


__all__ = ["ImageNet10DataModule"]
