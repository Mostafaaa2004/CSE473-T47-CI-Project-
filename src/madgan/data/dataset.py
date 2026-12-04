"""In-memory dataset loader, shared augmentation, local disk caching, and DataLoader builders."""

from __future__ import annotations

import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from madgan.core.config import load_base_config
from madgan.data._cache import _SESSION_NPZ_CACHE
from madgan.data.preprocessing.transforms import compute_train_channel_stats

# PyTorch and torchvision are available in Colab; allow non-torch helpers to run anywhere.
try:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    _BASE_DATASET = Dataset
except ImportError:
    torch = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment,misc]
    transforms = None  # type: ignore[assignment]
    _BASE_DATASET = object


def ensure_local_npz(
    source_path: str | Path,
    local_path: str | Path = "/content/imagenet10_64x64.npz",
) -> Path:
    """Copy the single ``.npz`` archive once to fast local storage (e.g., Colab ``/content``)."""
    src = Path(source_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Dataset archive not found: {src}")

    dst = Path(local_path).expanduser().resolve()
    if src == dst or not dst.parent.exists():
        return src

    src_size = src.stat().st_size
    if dst.exists() and dst.stat().st_size == src_size:
        return dst

    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=".tmp_npz_")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(str(src), str(tmp_path))
        os.replace(str(tmp_path), str(dst))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return dst


def load_npz_dataset(
    npz_path: str | Path,
    *,
    cache: bool = True,
) -> dict[str, np.ndarray]:
    """Load the single compressed ``.npz`` file into RAM (with optional session caching)."""
    path = Path(npz_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Dataset archive not found: {path}")

    st = path.stat()
    cache_key = (str(path), int(st.st_size), int(st.st_mtime_ns))
    if cache and cache_key in _SESSION_NPZ_CACHE:
        return _SESSION_NPZ_CACHE[cache_key]

    with np.load(path) as data:
        loaded = {
            "images": data["images"],
            "labels": data["labels"],
            "train_idx": data["train_idx"],
            "val_idx": data["val_idx"],
            "test_idx": data["test_idx"],
            "train_10pct_idx": data["train_10pct_idx"],
        }

    if cache:
        _SESSION_NPZ_CACHE[cache_key] = loaded
    return loaded


def get_one_val_index_per_class(
    npz_data: dict[str, np.ndarray],
    num_classes: int = 10,
) -> np.ndarray:
    """Return deterministic VAL row indices (one per class 0..num_classes-1)."""
    val_idx = np.asarray(npz_data["val_idx"], dtype=np.int64)
    labels = np.asarray(npz_data["labels"], dtype=np.int64)
    val_labels = labels[val_idx]

    selected: list[int] = []
    for cls_id in range(int(num_classes)):
        matches = np.where(val_labels == cls_id)[0]
        if matches.size == 0:
            raise ValueError(f"Class {cls_id} has no samples in val_idx.")
        selected.append(int(val_idx[int(matches[0])]))
    return np.asarray(selected, dtype=np.int64)


def uint8_hwc_to_float_chw(img_hwc: np.ndarray) -> np.ndarray:
    """Convert one ``(H, W, 3)`` uint8 image ``(0..255)`` to ``(3, H, W)`` float32 ``[0, 1]``."""
    arr = np.transpose(img_hwc, (2, 0, 1))
    return np.ascontiguousarray(arr, dtype=np.float32) / 255.0


def build_train_augmentation(aug_cfg: dict[str, Any] | None = None):
    """Build the shared image augmentation pipeline used by all image classifiers."""
    if transforms is None:
        raise ImportError("torchvision is required to build image augmentations.")

    cfg = aug_cfg if aug_cfg is not None else load_base_config()["augmentation"]
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.RandomCrop(
                int(cfg["random_crop_size"]),
                padding=int(cfg["random_crop_padding"]),
                padding_mode=str(cfg.get("random_crop_padding_mode", "reflect")),
            ),
            transforms.RandomHorizontalFlip(p=float(cfg["random_horizontal_flip_p"])),
            transforms.ColorJitter(
                brightness=float(cfg["color_jitter_brightness"]),
                contrast=float(cfg["color_jitter_contrast"]),
                saturation=float(cfg["color_jitter_saturation"]),
            ),
            transforms.ToTensor(),
        ]
    )


def seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python RNGs deterministically for each DataLoader worker."""
    del worker_id
    if torch is not None:
        worker_seed = torch.initial_seed() % (2**32)
    else:
        worker_seed = 47
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class ImageNet10Dataset(_BASE_DATASET):
    """PyTorch Dataset backed directly by in-RAM NumPy arrays and split indices."""

    def __init__(self, images, labels, indices, transform=None) -> None:
        self.images = images
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int):
        row = self.indices[pos]
        img_hwc = self.images[row]
        label = int(self.labels[row])

        if self.transform is not None:
            img_tensor = self.transform(img_hwc)
        else:
            img_tensor = torch.from_numpy(uint8_hwc_to_float_chw(img_hwc))

        return img_tensor, label


def make_dataloaders(
    npz_data: dict[str, np.ndarray],
    batch_size: int = 128,
    label_mode: str = "100pct",
    augment_train: bool = False,
    seed: int = 47,
    num_workers: int = 2,
    aug_cfg: dict[str, Any] | None = None,
):
    """Create TRAIN, VAL, and TEST DataLoaders from an in-RAM ``npz_data`` dict."""
    if torch is None:
        raise ImportError("PyTorch is required to create DataLoaders.")

    if label_mode == "100pct":
        train_indices = npz_data["train_idx"]
    elif label_mode == "10pct":
        train_indices = npz_data["train_10pct_idx"]
    else:
        raise ValueError(f"label_mode must be '100pct' or '10pct', got {label_mode!r}")

    train_transform = build_train_augmentation(aug_cfg) if augment_train else None

    train_ds = ImageNet10Dataset(
        npz_data["images"], npz_data["labels"], train_indices, transform=train_transform
    )
    val_ds = ImageNet10Dataset(
        npz_data["images"], npz_data["labels"], npz_data["val_idx"], transform=None
    )
    test_ds = ImageNet10Dataset(
        npz_data["images"], npz_data["labels"], npz_data["test_idx"], transform=None
    )

    gen = torch.Generator()
    gen.manual_seed(int(seed))
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=int(num_workers),
        pin_memory=pin,
        worker_init_fn=seed_worker,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=pin,
    )

    return {"train": train_loader, "val": val_loader, "test": test_loader}


__all__ = [
    "ImageNet10Dataset",
    "build_train_augmentation",
    "compute_train_channel_stats",
    "ensure_local_npz",
    "get_one_val_index_per_class",
    "load_npz_dataset",
    "make_dataloaders",
    "seed_worker",
    "uint8_hwc_to_float_chw",
]
