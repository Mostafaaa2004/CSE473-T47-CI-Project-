"""Tests for madgan.data.preprocessing.verify_dataset integrity, schema, split, and CLI checks."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from madgan.core.config import get_classes, load_base_config
from madgan.data.preprocessing.build_subset import build_subset, sha256_file
from madgan.data.preprocessing.verify_dataset import main, verify_dataset

NPZ_FILENAME = str(load_base_config()["dataset"]["npz_filename"])


def _build_tiny_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Create a minimal synthetic ImageNet-10 subset in tmp_path/data via build_subset."""
    classes = get_classes(load_base_config())
    raw_root = tmp_path / "raw"
    train_root = raw_root / "ILSVRC" / "Data" / "CLS-LOC" / "train"
    val_root = raw_root / "ILSVRC" / "Data" / "CLS-LOC" / "val"
    data_dir = tmp_path / "data"
    val_root.mkdir(parents=True)

    rng = np.random.RandomState(11)
    csv_rows = []
    val_num = 1

    for _label, synset, _name in classes:
        cls_dir = train_root / synset
        cls_dir.mkdir(parents=True)
        for i in range(4):
            arr = rng.randint(0, 255, (72, 96, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(cls_dir / f"{synset}_{i:04d}.JPEG")

        img_id = f"ILSVRC2012_val_{val_num:08d}"
        val_num += 1
        arr_val = rng.randint(0, 255, (72, 96, 3), dtype=np.uint8)
        Image.fromarray(arr_val, mode="RGB").save(val_root / f"{img_id}.JPEG")
        csv_rows.append((img_id, f"{synset} 0 0 64 64"))

    with (raw_root / "LOC_val_solution.csv").open("w", encoding="ascii", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ImageId", "PredictionString"])
        writer.writerows(csv_rows)

    npz_path, _meta = build_subset(input_root=raw_root, output_dir=data_dir)
    return data_dir, npz_path


def test_verify_dataset_passes_on_valid_build(tmp_path):
    data_dir, npz_path = _build_tiny_dataset(tmp_path)

    npz_data, report = verify_dataset(data_dir=data_dir, verbose=False)

    assert report["npz_path"] == str(npz_path.resolve())
    assert report["checksum_verified"] is True
    assert report["companion_files_verified"] is True
    assert report["sha256"] == sha256_file(npz_path)
    assert report["shapes"]["images"] == [50, 64, 64, 3]
    assert npz_data["images"].dtype == np.uint8
    assert report["counts"] == {
        "total": 50,
        "train": 30,
        "val": 10,
        "test": 10,
        "train_10pct": 10,
    }
    assert len(report["per_class_split_counts"]) == 10
    for cls_entry in report["per_class_split_counts"].values():
        assert cls_entry["train"] == 3
        assert cls_entry["val"] == 1
        assert cls_entry["test"] == 1
        assert cls_entry["train_10pct"] == 1


def test_verify_dataset_with_separate_cached_npz(tmp_path):
    data_dir, npz_path = _build_tiny_dataset(tmp_path)
    cache_dir = tmp_path / "local_cache"
    cache_dir.mkdir()
    cached_npz = cache_dir / NPZ_FILENAME
    shutil.copyfile(npz_path, cached_npz)

    npz_data, report = verify_dataset(data_dir=data_dir, npz_path=cached_npz, verbose=False)
    assert report["npz_path"] == str(cached_npz.resolve())
    assert report["data_dir"] == str(data_dir.resolve())
    assert report["checksum_verified"] is True
    assert report["companion_files_verified"] is True
    assert len(npz_data["images"]) == 50


def test_verify_dataset_fails_on_checksum_mismatch(tmp_path):
    data_dir, _npz_path = _build_tiny_dataset(tmp_path)
    checksum_path = data_dir / "checksums.json"
    checksums = json.loads(checksum_path.read_text(encoding="utf-8"))
    checksums[NPZ_FILENAME] = "0" * 64
    checksum_path.write_text(json.dumps(checksums, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="(?i)checksum"):
        verify_dataset(data_dir=data_dir, verbose=False)

    _npz_data, report = verify_dataset(data_dir=data_dir, verify_checksum=False, verbose=False)
    assert report["checksum_verified"] is False
    assert report["sha256"] is None


def test_verify_dataset_fails_on_missing_companion_files(tmp_path):
    data_dir, _npz_path = _build_tiny_dataset(tmp_path)
    (data_dir / "splits.json").unlink()

    with pytest.raises(FileNotFoundError, match="splits.json"):
        verify_dataset(data_dir=data_dir, verbose=False)

    _npz_data, report = verify_dataset(
        data_dir=data_dir, check_companion_files=False, verbose=False
    )
    assert report["companion_files_verified"] is False


def test_verify_dataset_fails_on_companion_npy_mismatch(tmp_path):
    data_dir, _npz_path = _build_tiny_dataset(tmp_path)
    train_npy = data_dir / "train_indices.npy"
    arr = np.load(train_npy)
    arr[0] = arr[-1]
    np.save(train_npy, arr)

    with pytest.raises(ValueError, match="train_indices.npy"):
        verify_dataset(data_dir=data_dir, verbose=False)


def test_verify_dataset_fails_on_split_leakage(tmp_path):
    data_dir, npz_path = _build_tiny_dataset(tmp_path)
    with np.load(npz_path) as data:
        payload = {k: data[k].copy() for k in data.files}

    # Introduce overlap between TRAIN and VAL while keeping total assignment count equal to 50.
    payload["val_idx"][0] = payload["train_idx"][0]
    np.savez_compressed(npz_path, **payload)

    checksum_path = data_dir / "checksums.json"
    checksum_path.write_text(
        json.dumps({NPZ_FILENAME: sha256_file(npz_path)}, indent=2),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Leakage"):
        verify_dataset(data_dir=data_dir, check_companion_files=False, verbose=False)


def test_verify_dataset_cli_returns_zero_and_nonzero(tmp_path):
    data_dir, _npz_path = _build_tiny_dataset(tmp_path)

    assert main(["--data-dir", str(data_dir), "--quiet"]) == 0

    checksum_path = data_dir / "checksums.json"
    checksum_path.write_text(json.dumps({NPZ_FILENAME: "f" * 64}), encoding="utf-8")

    assert main(["--data-dir", str(data_dir), "--quiet"]) == 1
