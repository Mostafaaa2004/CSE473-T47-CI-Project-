"""Tests for stratified dataset splitting, zero-leakage assertions, and subset builder."""

from __future__ import annotations

import numpy as np

from src.preprocessing.build_subset import run_smoke_test
from src.preprocessing.splits import (
    make_stratified_subset,
    make_stratified_train_val_split,
    verify_splits,
)


def test_stratified_splits_zero_overlap():
    labels = np.repeat(np.arange(10, dtype=np.int64), 30)  # 300 train-pool samples
    train_idx, val_idx = make_stratified_train_val_split(labels, val_fraction=0.10, seed=47)
    test_idx = np.arange(300, 350, dtype=np.int64)
    train_10pct_idx = make_stratified_subset(train_idx, labels, fraction=0.10, seed=47)

    verify_splits(train_idx, val_idx, test_idx, train_10pct_idx)

    assert len(train_idx) == 270
    assert len(val_idx) == 30
    assert len(train_10pct_idx) == 30

    # Verify exact per-class stratification (27 train, 3 val, 3 train_10pct per class).
    for cls_id in range(10):
        assert int(np.sum(labels[train_idx] == cls_id)) == 27
        assert int(np.sum(labels[val_idx] == cls_id)) == 3
        assert int(np.sum(labels[train_10pct_idx] == cls_id)) == 3


def test_build_subset_smoke_test():
    run_smoke_test()
