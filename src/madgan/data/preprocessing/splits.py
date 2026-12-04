"""Deterministic stratified TRAIN / VAL / 10%-subset splitting and leakage checks."""

from __future__ import annotations

import numpy as np


def make_stratified_train_val_split(
    labels,
    val_fraction: float = 0.10,
    seed: int = 47,
    num_classes: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Split train-pool row numbers into TRAIN and VAL with equal ratio per class."""
    rng = np.random.RandomState(int(seed))
    labels_arr = np.asarray(labels, dtype=np.int64)

    train_idx: list[int] = []
    val_idx: list[int] = []

    for label in range(int(num_classes)):
        cls_positions = np.where(labels_arr == label)[0]
        if len(cls_positions) < 2:
            raise ValueError(f"Class {label} has fewer than 2 samples ({len(cls_positions)}).")

        shuffled = rng.permutation(cls_positions)
        n_val = max(1, int(round(len(cls_positions) * float(val_fraction))))
        val_idx.extend(shuffled[:n_val].tolist())
        train_idx.extend(shuffled[n_val:].tolist())

    return np.array(sorted(train_idx), dtype=np.int64), np.array(sorted(val_idx), dtype=np.int64)


def make_stratified_subset(
    candidate_indices,
    all_labels,
    fraction: float = 0.10,
    seed: int = 47,
    num_classes: int = 10,
) -> np.ndarray:
    """Pick one fixed stratified subset (e.g., 10% labelled TRAIN) from candidate_indices."""
    rng = np.random.RandomState(int(seed))
    cand_arr = np.asarray(candidate_indices, dtype=np.int64)
    cand_labels = np.asarray(all_labels, dtype=np.int64)[cand_arr]

    chosen: list[int] = []
    for label in range(int(num_classes)):
        cls_idx = cand_arr[cand_labels == label]
        shuffled = rng.permutation(cls_idx)
        n_take = max(1, int(round(len(cls_idx) * float(fraction))))
        chosen.extend(shuffled[:n_take].tolist())

    return np.array(sorted(chosen), dtype=np.int64)


def verify_splits(train_idx, val_idx, test_idx, train_10pct_idx) -> None:
    """Crash immediately if any split leaks into another split."""
    s_train = set(np.asarray(train_idx, dtype=np.int64).tolist())
    s_val = set(np.asarray(val_idx, dtype=np.int64).tolist())
    s_test = set(np.asarray(test_idx, dtype=np.int64).tolist())
    s_10pct = set(np.asarray(train_10pct_idx, dtype=np.int64).tolist())

    assert s_train.isdisjoint(s_val), "Leakage: TRAIN and VAL overlap!"
    assert s_train.isdisjoint(s_test), "Leakage: TRAIN and TEST overlap!"
    assert s_val.isdisjoint(s_test), "Leakage: VAL and TEST overlap!"
    assert s_10pct.issubset(s_train), "Error: 10% subset contains non-TRAIN indices!"


__all__ = [
    "make_stratified_subset",
    "make_stratified_train_val_split",
    "verify_splits",
]
