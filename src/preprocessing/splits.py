# Small module: deterministic stratified TRAIN / VAL / 10%-subset splitting.

import numpy as np

from src.utils.config import get_classes, load_base_config

_BASE_CFG = load_base_config()
NUM_CLASSES = len(get_classes(_BASE_CFG))
SPLIT_SEED = int(_BASE_CFG["splits"]["split_seed"])
VAL_FRACTION = float(_BASE_CFG["splits"]["val_fraction"])
TEN_PERCENT_FRACTION = float(_BASE_CFG["splits"]["ten_percent_fraction"])


def make_stratified_train_val_split(labels, val_fraction=VAL_FRACTION, seed=SPLIT_SEED):
    """Split train-pool row numbers into TRAIN and VAL with equal ratio per class."""
    # Private random generator locked to 'seed' so every teammate gets the exact same split.
    rng = np.random.RandomState(seed)
    labels_arr = np.asarray(labels, dtype=np.int64)

    train_idx = []
    val_idx = []

    for label in range(NUM_CLASSES):
        # Find all row numbers where the image belongs to this class.
        cls_positions = np.where(labels_arr == label)[0]
        if len(cls_positions) < 2:
            raise ValueError(f"Class {label} has fewer than 2 samples ({len(cls_positions)}).")

        # Shuffle this class's row numbers reproducibly.
        shuffled = rng.permutation(cls_positions)

        # Pick 10% (at least 1 image) for VAL, and keep the remaining 90% for TRAIN.
        n_val = max(1, int(round(len(cls_positions) * val_fraction)))
        val_idx.extend(shuffled[:n_val].tolist())
        train_idx.extend(shuffled[n_val:].tolist())

    # Sort row numbers so the saved index arrays are clean and predictable.
    return np.array(sorted(train_idx), dtype=np.int64), np.array(sorted(val_idx), dtype=np.int64)


def make_stratified_subset(
    candidate_indices,
    all_labels,
    fraction=TEN_PERCENT_FRACTION,
    seed=SPLIT_SEED,
):
    """Pick one fixed stratified subset (e.g. 10% labelled TRAIN) from candidate_indices."""
    rng = np.random.RandomState(seed)
    cand_arr = np.asarray(candidate_indices, dtype=np.int64)
    cand_labels = np.asarray(all_labels, dtype=np.int64)[cand_arr]

    chosen = []
    for label in range(NUM_CLASSES):
        # Keep only the candidate row numbers belonging to this class.
        cls_idx = cand_arr[cand_labels == label]
        shuffled = rng.permutation(cls_idx)
        n_take = max(1, int(round(len(cls_idx) * fraction)))
        chosen.extend(shuffled[:n_take].tolist())

    return np.array(sorted(chosen), dtype=np.int64)


def verify_splits(train_idx, val_idx, test_idx, train_10pct_idx):
    """Crash immediately if any split leaks into another split."""
    s_train = set(train_idx.tolist())
    s_val = set(val_idx.tolist())
    s_test = set(test_idx.tolist())
    s_10pct = set(train_10pct_idx.tolist())

    # isdisjoint() returns True only if two sets share ZERO elements.
    assert s_train.isdisjoint(s_val), "Leakage: TRAIN and VAL overlap!"
    assert s_train.isdisjoint(s_test), "Leakage: TRAIN and TEST overlap!"
    assert s_val.isdisjoint(s_test), "Leakage: VAL and TEST overlap!"
    assert s_10pct.issubset(s_train), "Error: 10% subset contains non-TRAIN indices!"