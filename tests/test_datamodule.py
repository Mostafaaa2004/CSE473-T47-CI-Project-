"""Phase 1 tests for madgan.data: zero import-time IO, autoreload-safe cache, DataModule, and LatentScaler."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import madgan.data._cache as cache_mod
from madgan.data import (
    ImageNet10DataModule,
    LatentDataModule,
    LatentScaler,
    clear_session_cache,
    load_npz_dataset,
)


def _make_synthetic_npz_dict(seed: int = 47) -> dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)
    images = rng.randint(0, 255, size=(100, 64, 64, 3), dtype=np.uint8)
    # 10 per class: 7 train, 2 val, 1 test; train_10pct takes 2 per class (20 total)
    labels = np.repeat(np.arange(10, dtype=np.int64), 10)
    train_idx = np.array([c * 10 + i for c in range(10) for i in range(7)], dtype=np.int64)
    val_idx = np.array([c * 10 + i for c in range(10) for i in (7, 8)], dtype=np.int64)
    test_idx = np.array([c * 10 + 9 for c in range(10)], dtype=np.int64)
    train_10pct_idx = np.array([c * 10 + i for c in range(10) for i in (0, 1)], dtype=np.int64)
    return {
        "images": images,
        "labels": labels,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "train_10pct_idx": train_10pct_idx,
    }


def test_import_madgan_data_zero_yaml_reads():
    code = (
        "import builtins; "
        "reads = []; "
        "real_open = builtins.open; "
        "builtins.open = lambda f, *a, **kw: (reads.append(str(f)), real_open(f, *a, **kw))[1]; "
        "import madgan, madgan.data; "
        "yaml_reads = [p for p in reads if 'base.yaml' in p or 'defaults.yaml' in p]; "
        "assert yaml_reads == [], f'Unexpected YAML reads: {yaml_reads}'"
    )
    subprocess.run([sys.executable, "-c", code], cwd="/tmp", check=True)


def test_session_npz_cache_hit_invalidation_and_reload_survival(tmp_path: Path):
    clear_session_cache()
    npz_path = tmp_path / "cached.npz"
    d1 = _make_synthetic_npz_dict(seed=1)
    np.savez_compressed(npz_path, **d1)

    loaded_1 = load_npz_dataset(npz_path, cache=True)
    loaded_2 = load_npz_dataset(npz_path, cache=True)
    assert loaded_1 is loaded_2

    # Survives importlib.reload(cache_mod) AND simulated IPython superreload.
    importlib.reload(cache_mod)
    assert load_npz_dataset(npz_path, cache=True) is loaded_1

    new_ns = {"__name__": cache_mod.__name__}
    exec(Path(cache_mod.__file__).read_text(encoding="utf-8"), new_ns)
    cache_mod.__dict__.update(new_ns)
    assert load_npz_dataset(npz_path, cache=True) is loaded_1

    # Modifying file size/mtime invalidates cache cleanly.
    d2 = _make_synthetic_npz_dict(seed=2)
    d2["images"] = d2["images"][:50]
    d2["labels"] = np.repeat(np.arange(10, dtype=np.int64), 5)
    d2["train_idx"] = np.array([c * 5 + i for c in range(10) for i in range(3)], dtype=np.int64)
    d2["val_idx"] = np.array([c * 5 + 3 for c in range(10)], dtype=np.int64)
    d2["test_idx"] = np.array([c * 5 + 4 for c in range(10)], dtype=np.int64)
    d2["train_10pct_idx"] = np.array([c * 5 for c in range(10)], dtype=np.int64)
    np.savez_compressed(npz_path, **d2)

    loaded_3 = load_npz_dataset(npz_path, cache=True)
    assert loaded_3 is not loaded_1
    assert loaded_3["images"].shape[0] == 50
    clear_session_cache()


def test_imagenet10_datamodule_test_guard_label_fractions_and_grid(tmp_path: Path):
    npz_path = tmp_path / "dm.npz"
    np.savez_compressed(npz_path, **_make_synthetic_npz_dict(seed=47))

    dm100 = ImageNet10DataModule(npz_path, batch_size=16, label_fraction=1.0, num_workers=0)
    assert len(dm100.train_loader().dataset) == 70
    assert len(dm100.val_loader().dataset) == 20

    with pytest.raises(PermissionError, match="allow_test=True"):
        dm100.test_loader()
    assert len(dm100.test_loader(allow_test=True).dataset) == 10

    grid = dm100.val_class_grid_batch()
    assert grid.shape == (10, 3, 64, 64)
    assert grid.dtype == torch.float32
    assert (grid >= 0.0).all() and (grid <= 1.0).all()

    dm10 = ImageNet10DataModule(npz_path, batch_size=16, label_fraction=0.1, num_workers=0)
    assert len(dm10.train_loader().dataset) == 20
    assert len(dm10.val_loader().dataset) == 20

    cfg = dm10.get_config()
    rebuilt = ImageNet10DataModule.from_config(cfg)
    assert rebuilt.label_fraction == 0.1
    assert rebuilt.batch_size == 16


def test_imagenet10_datamodule_synthetic_mixing_train_only():
    npz_dict = _make_synthetic_npz_dict(seed=47)
    rng = np.random.RandomState(99)
    # 2 synthetic images per class (20 total); 10% real train has 2/class -> ratio 0.5 adds 1/class = +10
    syn_imgs = rng.randint(0, 255, size=(20, 64, 64, 3), dtype=np.uint8)
    syn_lbls = np.repeat(np.arange(10, dtype=np.int64), 2)

    dm = ImageNet10DataModule(
        npz_dict,
        batch_size=16,
        label_fraction=0.1,
        num_workers=0,
        synthetic_images=syn_imgs,
        synthetic_labels=syn_lbls,
        synthetic_ratio=0.5,
    )
    assert len(dm.train_loader().dataset) == 30
    assert len(dm.val_loader().dataset) == 20
    assert len(dm.test_loader(allow_test=True).dataset) == 10


def test_latent_scaler_train_only_fit_and_datamodule_guard():
    scaler = LatentScaler()
    with pytest.raises(RuntimeError, match="not fitted"):
        scaler.transform(np.zeros((4, 8), dtype=np.float32))

    rng = np.random.RandomState(11)
    z_tr = rng.randn(40, 8).astype(np.float32) * 3.0 + 5.0
    z_tr_10 = z_tr[:10]
    z_va = rng.randn(10, 8).astype(np.float32)
    z_te = rng.randn(10, 8).astype(np.float32) + 100.0

    scaler.fit(z_tr)
    z_tr_norm = scaler.transform(z_tr)
    assert np.allclose(z_tr_norm.mean(axis=0), 0.0, atol=1e-5)

    rebuilt = LatentScaler.from_state_dict(scaler.state_dict())
    assert np.allclose(rebuilt.transform(z_va), scaler.transform(z_va))

    lat_dict = {
        "z_train": z_tr,
        "y_train": np.arange(40) % 10,
        "z_train_10pct": z_tr_10,
        "y_train_10pct": np.arange(10) % 10,
        "z_val": z_va,
        "y_val": np.arange(10) % 10,
        "z_test": z_te,
        "y_test": np.arange(10) % 10,
    }
    ldm_a = LatentDataModule(lat_dict, label_fraction=1.0, batch_size=16)
    ldm_b = LatentDataModule({**lat_dict, "z_val": z_va * 50.0, "z_test": z_te * 0.0}, label_fraction=1.0, batch_size=16)
    ldm_a.setup()
    ldm_b.setup()
    # Mutating VAL/TEST must not affect fitted scaler statistics.
    assert np.allclose(ldm_a.scaler.mean_, ldm_b.scaler.mean_)
    assert np.allclose(ldm_a.scaler.std_, ldm_b.scaler.std_)
    assert ldm_a.latent_dim == 8
    assert len(ldm_a.train_loader().dataset) == 40

    with pytest.raises(PermissionError, match="allow_test=True"):
        ldm_a.test_loader()
    assert len(ldm_a.test_loader(allow_test=True).dataset) == 10


def test_preview_grid_splits_and_test_guard(tmp_path):
    import matplotlib.pyplot as plt
    import madgan as mg

    npz_dict = _make_synthetic_npz_dict(seed=47)
    dm = ImageNet10DataModule(npz_dict, batch_size=16, num_workers=0)

    fig_train = dm.preview(split="train", show=False)
    assert fig_train is not None
    assert len(fig_train.axes) == 10
    assert all(len(ax.images) == 1 for ax in fig_train.axes)
    plt.close(fig_train)

    save_out = tmp_path / "preview_val_2x.png"
    fig_val = mg.preview(
        dm,
        split="val",
        samples_per_class=2,
        seed=47,
        save_path=save_out,
        show=False,
    )
    assert fig_val is not None
    assert len(fig_val.axes) == 20
    assert save_out.exists() and save_out.stat().st_size > 0
    plt.close(fig_val)

    with pytest.raises(PermissionError, match="allow_test=True"):
        dm.preview(split="test", show=False)

    fig_test = dm.preview(split="test", allow_test=True, show=False)
    assert fig_test is not None
    assert len(fig_test.axes) == 10
    plt.close(fig_test)
