"""Split-safe DataModules, datasets, latent scalers, caching, and preprocessing."""

from madgan.data._cache import clear_session_cache
from madgan.data.datamodule import ImageNet10DataModule
from madgan.data.dataset import (
    ImageNet10Dataset,
    build_train_augmentation,
    compute_train_channel_stats,
    ensure_local_npz,
    get_one_val_index_per_class,
    load_npz_dataset,
    make_dataloaders,
    seed_worker,
    uint8_hwc_to_float_chw,
)
from madgan.data.latents import LatentDataModule, LatentScaler
from madgan.data.preprocessing import build_subset, verify_dataset, verify_splits
from madgan.data.viz import preview, preview_reconstructions

__all__ = [
    "ImageNet10DataModule",
    "ImageNet10Dataset",
    "LatentDataModule",
    "LatentScaler",
    "build_subset",
    "build_train_augmentation",
    "clear_session_cache",
    "compute_train_channel_stats",
    "ensure_local_npz",
    "get_one_val_index_per_class",
    "load_npz_dataset",
    "make_dataloaders",
    "preview",
    "preview_reconstructions",
    "seed_worker",
    "uint8_hwc_to_float_chw",
    "verify_dataset",
    "verify_splits",
]
