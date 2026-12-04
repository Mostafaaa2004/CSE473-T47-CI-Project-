"""Tests for dataset loading, local .npz caching, deterministic DataLoaders, and VAL class sampling."""

from __future__ import annotations

import numpy as np
import torch

from madgan.data.dataset import (
    compute_train_channel_stats,
    ensure_local_npz,
    get_one_val_index_per_class,
    load_npz_dataset,
    make_dataloaders,
    seed_worker,
)


def _make_synthetic_npz_dict(seed: int = 47) -> dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)
    images = rng.randint(0, 255, size=(100, 64, 64, 3), dtype=np.uint8)
    # 10 images per class 0..9: first 7 train, next 2 val, last 1 test.
    labels = np.repeat(np.arange(10, dtype=np.int64), 10)
    train_idx = np.array([c * 10 + i for c in range(10) for i in range(7)], dtype=np.int64)
    val_idx = np.array([c * 10 + i for c in range(10) for i in (7, 8)], dtype=np.int64)
    test_idx = np.array([c * 10 + 9 for c in range(10)], dtype=np.int64)
    train_10pct_idx = np.array([c * 10 for c in range(10)], dtype=np.int64)
    return {
        "images": images,
        "labels": labels,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "train_10pct_idx": train_10pct_idx,
    }


def test_ensure_local_npz_copies_atomically_and_skips_redundant(tmp_path):
    src_dir = tmp_path / "drive"
    dst_dir = tmp_path / "local"
    src_dir.mkdir()
    dst_dir.mkdir()

    src_npz = src_dir / "sample.npz"
    dst_npz = dst_dir / "sample.npz"
    np.savez_compressed(src_npz, x=np.arange(16, dtype=np.uint8))

    out1 = ensure_local_npz(src_npz, local_path=dst_npz)
    assert out1 == dst_npz.resolve()
    assert dst_npz.exists()
    mtime_first = dst_npz.stat().st_mtime_ns

    # Second call with matching byte size must skip re-copying.
    out2 = ensure_local_npz(src_npz, local_path=dst_npz)
    assert out2 == dst_npz.resolve()
    assert dst_npz.stat().st_mtime_ns == mtime_first

    # Non-existent local parent (e.g., /content on laptop) cleanly returns source_path.
    missing_parent_dst = tmp_path / "no_such_dir" / "sample.npz"
    assert ensure_local_npz(src_npz, local_path=missing_parent_dst) == src_npz.resolve()


def test_get_one_val_index_per_class_returns_10_unique_val_classes():
    npz_data = _make_synthetic_npz_dict()
    selected = get_one_val_index_per_class(npz_data)

    assert selected.shape == (10,)
    assert len(set(selected.tolist())) == 10
    assert set(selected.tolist()).issubset(set(npz_data["val_idx"].tolist()))
    assert npz_data["labels"][selected].tolist() == list(range(10))


def test_dataset_compute_train_channel_stats_and_roundtrip(tmp_path):
    npz_data = _make_synthetic_npz_dict()
    npz_path = tmp_path / "synthetic.npz"
    np.savez_compressed(npz_path, **npz_data)
    loaded = load_npz_dataset(npz_path)

    mean, std = compute_train_channel_stats(loaded["images"], loaded["train_idx"])
    assert len(mean) == 3 and len(std) == 3
    assert all(0.0 <= m <= 1.0 for m in mean)
    assert all(s > 0.0 for s in std)


from madgan.core.seed import set_seed


def test_make_dataloaders_augmented_determinism_and_seed_worker():
    npz_data = _make_synthetic_npz_dict()
    seed_worker(0)

    set_seed(47)
    loaders_a = make_dataloaders(
        npz_data, batch_size=16, label_mode="100pct", augment_train=True, seed=47, num_workers=0
    )
    xb_a, yb_a = next(iter(loaders_a["train"]))

    set_seed(47)
    loaders_b = make_dataloaders(
        npz_data, batch_size=16, label_mode="100pct", augment_train=True, seed=47, num_workers=0
    )
    xb_b, yb_b = next(iter(loaders_b["train"]))

    assert xb_a.shape == (16, 3, 64, 64)
    assert xb_a.dtype == torch.float32
    assert (xb_a >= 0.0).all() and (xb_a <= 1.0).all()
    assert torch.equal(yb_a, yb_b)
    assert torch.allclose(xb_a, xb_b)
