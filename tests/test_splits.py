"""Tests for stratified splitting, image preprocessing, corrupt-file handling, and subset building."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from madgan.core.config import get_classes, load_base_config
from madgan.data.preprocessing.build_subset import build_subset, run_smoke_test
from madgan.data.preprocessing.imagenet_io import load_val_ground_truth
from madgan.data.preprocessing.splits import (
    make_stratified_subset,
    make_stratified_train_val_split,
    verify_splits,
)
from madgan.data.preprocessing.transforms import compute_train_channel_stats, preprocess_image


def test_stratified_splits_zero_overlap():
    labels = np.repeat(np.arange(10, dtype=np.int64), 30)  # 300 train-pool samples
    train_idx, val_idx = make_stratified_train_val_split(labels, val_fraction=0.10, seed=47)
    test_idx = np.arange(300, 350, dtype=np.int64)
    train_10pct_idx = make_stratified_subset(train_idx, labels, fraction=0.10, seed=47)

    verify_splits(train_idx, val_idx, test_idx, train_10pct_idx)

    assert len(train_idx) == 270
    assert len(val_idx) == 30
    assert len(train_10pct_idx) == 30

    for cls_id in range(10):
        assert int(np.sum(labels[train_idx] == cls_id)) == 27
        assert int(np.sum(labels[val_idx] == cls_id)) == 3
        assert int(np.sum(labels[train_10pct_idx] == cls_id)) == 3


def test_preprocess_image_return_mode_and_corrupt_rejection(tmp_path):
    rgb_path = tmp_path / "rgb.jpg"
    l_path = tmp_path / "gray.jpg"
    cmyk_path = tmp_path / "cmyk.jpg"
    bad_path = tmp_path / "corrupt.jpg"

    rng = np.random.RandomState(7)
    Image.fromarray(rng.randint(0, 255, (80, 120, 3), dtype=np.uint8), mode="RGB").save(rgb_path)
    Image.fromarray(rng.randint(0, 255, (100, 70), dtype=np.uint8), mode="L").save(l_path)
    Image.fromarray(rng.randint(0, 255, (90, 90, 4), dtype=np.uint8), mode="CMYK").save(cmyk_path)
    bad_path.write_bytes(b"corrupted-jpeg-bytes")

    arr_rgb, mode_rgb = preprocess_image(rgb_path, target_size=64, return_mode=True)
    arr_l, mode_l = preprocess_image(l_path, target_size=64, return_mode=True)
    arr_cmyk, mode_cmyk = preprocess_image(cmyk_path, target_size=64, return_mode=True)

    assert arr_rgb.shape == (64, 64, 3) and arr_rgb.dtype == np.uint8 and mode_rgb == "RGB"
    assert arr_l.shape == (64, 64, 3) and mode_l == "L"
    assert arr_cmyk.shape == (64, 64, 3) and mode_cmyk == "CMYK"

    with pytest.raises(Exception):
        preprocess_image(bad_path, target_size=64, return_mode=True)


def test_load_val_ground_truth_rejects_txt(tmp_path):
    val_dir = tmp_path / "val"
    val_dir.mkdir()
    txt_gt = tmp_path / "ILSVRC2012_validation_ground_truth.txt"
    txt_gt.write_text("1\n2\n", encoding="ascii")

    with pytest.raises(ValueError, match="synset names"):
        load_val_ground_truth(txt_gt, val_dir)


def test_compute_train_channel_stats_zero_leakage():
    rng = np.random.RandomState(9)
    images = rng.randint(0, 255, size=(20, 64, 64, 3), dtype=np.uint8)
    train_idx = np.arange(0, 10, dtype=np.int64)

    mean_a, std_a = compute_train_channel_stats(images, train_idx)
    mutated = images.copy()
    mutated[10:] = 255  # Mutate VAL/TEST rows completely.
    mean_b, std_b = compute_train_channel_stats(mutated, train_idx)

    assert mean_a == mean_b
    assert std_a == std_b


def test_build_subset_logs_corrupt_files_and_table11_metadata(tmp_path):
    classes = get_classes(load_base_config())
    raw_root = tmp_path / "raw"
    train_root = raw_root / "ILSVRC" / "Data" / "CLS-LOC" / "train"
    val_root = raw_root / "ILSVRC" / "Data" / "CLS-LOC" / "val"
    out_dir = tmp_path / "out"
    val_root.mkdir(parents=True)

    rng = np.random.RandomState(55)
    csv_rows = []
    val_idx = 1
    for label, synset, _name in classes:
        cls_dir = train_root / synset
        cls_dir.mkdir(parents=True)
        if label == 2:
            (cls_dir / f"{synset}_broken.JPEG").write_bytes(b"INVALID")
        for i in range(10):
            mode = "L" if (label == 0 and i == 0) else "RGB"
            shape = (72, 96) if mode == "L" else (72, 96, 3)
            Image.fromarray(rng.randint(0, 255, shape, dtype=np.uint8), mode=mode).save(
                cls_dir / f"{synset}_{i:04d}.JPEG"
            )
        for _ in range(2):
            img_id = f"ILSVRC2012_val_{val_idx:08d}"
            val_idx += 1
            Image.fromarray(rng.randint(0, 255, (72, 96, 3), dtype=np.uint8), mode="RGB").save(
                val_root / f"{img_id}.JPEG"
            )
            csv_rows.append((img_id, f"{synset} 0 0 64 64"))

    with (raw_root / "LOC_val_solution.csv").open("w", encoding="ascii", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ImageId", "PredictionString"])
        writer.writerows(csv_rows)

    npz_path, meta = build_subset(input_root=raw_root, output_dir=out_dir)
    assert npz_path.exists()
    assert meta["rejected_count"] == 1
    assert meta["rejected_files"][0]["split_pool"] == "train_pool"
    assert meta["rejected_files"][0]["filename"].endswith("_broken.JPEG")
    assert meta["total_non_rgb_converted"] == 1
    assert meta["converted_modes_by_class"]["0"]["L"] == 1
    assert len(meta["per_class_split_counts"]) == 10
    assert meta["per_class_split_counts"]["0"]["test"] == 2


def test_build_subset_smoke_test():
    run_smoke_test()
