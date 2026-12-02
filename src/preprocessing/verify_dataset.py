"""Verify downloaded .npz dataset integrity, schema, split leakage, and companion metadata."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from src.data.dataset import load_npz_dataset
from src.preprocessing.build_subset import sha256_file
from src.preprocessing.splits import verify_splits
from src.utils.config import get_classes, get_paths, load_base_config

_BASE_CFG = load_base_config()
CLASSES = get_classes(_BASE_CFG)
NUM_CLASSES = len(CLASSES)
IMAGE_SIZE = int(_BASE_CFG["dataset"]["image_size"])
IMAGE_CHANNELS = int(_BASE_CFG["dataset"]["image_channels"])
NPZ_FILENAME = str(_BASE_CFG["dataset"]["npz_filename"])

COMPANION_NPY_MAP = {
    "train_idx": "train_indices.npy",
    "val_idx": "val_indices.npy",
    "test_idx": "test_indices.npy",
    "train_10pct_idx": "train_10pct_indices.npy",
}
COMPANION_JSON_FILES = ("splits.json", "dataset_meta.json")


def _resolve_target_paths(
    data_dir: str | Path | None,
    npz_path: str | Path | None,
) -> tuple[Path, Path]:
    """Resolve the data directory and target .npz path."""
    if data_dir is not None:
        resolved_data_dir = Path(data_dir).expanduser().resolve()
    elif npz_path is not None:
        resolved_data_dir = Path(npz_path).expanduser().resolve().parent
    else:
        resolved_data_dir = get_paths()["data_dir"]

    resolved_npz_path = (
        Path(npz_path).expanduser().resolve()
        if npz_path is not None
        else resolved_data_dir / NPZ_FILENAME
    )
    return resolved_data_dir, resolved_npz_path


def _check_required_files(
    resolved_data_dir: Path,
    resolved_npz_path: Path,
    verify_checksum: bool,
    check_companion_files: bool,
) -> None:
    """Ensure all required dataset artifacts exist before loading."""
    required: list[Path] = [resolved_npz_path]
    if verify_checksum:
        required.append(resolved_data_dir / "checksums.json")
    if check_companion_files:
        required.extend(resolved_data_dir / fname for fname in COMPANION_NPY_MAP.values())
        required.extend(resolved_data_dir / fname for fname in COMPANION_JSON_FILES)

    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required dataset file(s):\n  - " + "\n  - ".join(missing)
        )


def _verify_checksum(resolved_data_dir: Path, resolved_npz_path: Path) -> str:
    """Validate SHA-256 of the .npz archive against checksums.json."""
    checksum_path = resolved_data_dir / "checksums.json"
    checksums = json.loads(checksum_path.read_text(encoding="utf-8"))
    if not isinstance(checksums, dict):
        raise ValueError(f"Expected JSON mapping in {checksum_path}.")

    if resolved_npz_path.name in checksums:
        expected_sha256 = str(checksums[resolved_npz_path.name]).strip().lower()
    elif NPZ_FILENAME in checksums:
        expected_sha256 = str(checksums[NPZ_FILENAME]).strip().lower()
    else:
        raise ValueError(
            f"Neither '{resolved_npz_path.name}' nor '{NPZ_FILENAME}' found in {checksum_path}."
        )

    actual_sha256 = sha256_file(resolved_npz_path).lower()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 checksum mismatch for {resolved_npz_path}:\n"
            f"  expected: {expected_sha256}\n"
            f"  actual:   {actual_sha256}"
        )
    return actual_sha256


def _validate_split_index_array(name: str, arr: np.ndarray, num_images: int) -> None:
    """Validate that a split index array is 1D integer, non-empty, unique, and in bounds."""
    if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Split '{name}' must be a 1D integer array, got shape={arr.shape}, dtype={arr.dtype}.")
    if arr.size == 0:
        raise ValueError(f"Split '{name}' must be non-empty.")
    if len(np.unique(arr)) != len(arr):
        raise ValueError(f"Split '{name}' contains duplicate indices.")
    if int(arr.min()) < 0 or int(arr.max()) >= num_images:
        raise ValueError(
            f"Split '{name}' has out-of-range indices [{int(arr.min())}, {int(arr.max())}] for {num_images} images."
        )


def _validate_npz_contents(npz_data: dict[str, np.ndarray]) -> None:
    """Validate image/label tensors, split index arrays, and zero-leakage invariants."""
    images = npz_data["images"]
    labels = npz_data["labels"]

    expected_tail = (IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS)
    if images.ndim != 4 or images.shape[1:] != expected_tail or images.dtype != np.uint8 or len(images) == 0:
        raise ValueError(
            f"Invalid 'images' array: expected non-empty (N, {IMAGE_SIZE}, {IMAGE_SIZE}, {IMAGE_CHANNELS}) uint8, "
            f"got shape={images.shape}, dtype={images.dtype}."
        )

    num_images = len(images)
    if labels.ndim != 1 or len(labels) != num_images or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(
            f"Invalid 'labels' array: expected 1D integer of length {num_images}, "
            f"got shape={labels.shape}, dtype={labels.dtype}."
        )
    if int(labels.min()) < 0 or int(labels.max()) >= NUM_CLASSES:
        raise ValueError(
            f"Labels out of range [0, {NUM_CLASSES - 1}]: min={int(labels.min())}, max={int(labels.max())}."
        )

    for split_key in ("train_idx", "val_idx", "test_idx", "train_10pct_idx"):
        _validate_split_index_array(split_key, npz_data[split_key], num_images)

    train_idx = npz_data["train_idx"]
    val_idx = npz_data["val_idx"]
    test_idx = npz_data["test_idx"]
    train_10pct_idx = npz_data["train_10pct_idx"]

    assigned = len(train_idx) + len(val_idx) + len(test_idx)
    if assigned != num_images:
        raise ValueError(
            f"train_idx ({len(train_idx)}) + val_idx ({len(val_idx)}) + test_idx ({len(test_idx)}) "
            f"= {assigned} does not equal total images ({num_images})."
        )

    try:
        verify_splits(train_idx, val_idx, test_idx, train_10pct_idx)
    except AssertionError as exc:
        raise ValueError(str(exc)) from exc


def _compute_per_class_counts(
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    train_10pct_idx: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute per-class split counts keyed by string label ('0'..'9')."""
    counts: dict[str, dict[str, Any]] = {}
    for label, synset, name in CLASSES:
        n_train = int(np.sum(labels[train_idx] == label))
        n_val = int(np.sum(labels[val_idx] == label))
        n_test = int(np.sum(labels[test_idx] == label))
        n_10pct = int(np.sum(labels[train_10pct_idx] == label))
        counts[str(label)] = {
            "label": int(label),
            "synset": synset,
            "name": name,
            "train": n_train,
            "val": n_val,
            "test": n_test,
            "train_10pct": n_10pct,
            "total": n_train + n_val + n_test,
        }
    return counts


def _verify_companion_files(
    resolved_data_dir: Path,
    npz_data: dict[str, np.ndarray],
    per_class_counts: dict[str, dict[str, Any]],
) -> None:
    """Cross-check standalone .npy index files, splits.json, and dataset_meta.json against the .npz."""
    for key, fname in COMPANION_NPY_MAP.items():
        npy_path = resolved_data_dir / fname
        arr = np.load(npy_path)
        if not np.array_equal(arr, npz_data[key]):
            raise ValueError(f"Mismatch between {fname} and '{key}' inside {NPZ_FILENAME}.")

    splits_path = resolved_data_dir / "splits.json"
    splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
    expected_counts = {
        "total": int(len(npz_data["labels"])),
        "train": int(len(npz_data["train_idx"])),
        "val": int(len(npz_data["val_idx"])),
        "test": int(len(npz_data["test_idx"])),
        "train_10pct": int(len(npz_data["train_10pct_idx"])),
    }
    if splits_data.get("counts") != expected_counts:
        raise ValueError(
            f"Split counts mismatch in {splits_path}: expected {expected_counts}, got {splits_data.get('counts')}."
        )
    for key in ("train_idx", "val_idx", "test_idx", "train_10pct_idx"):
        if splits_data.get(key) != npz_data[key].tolist():
            raise ValueError(f"Index list '{key}' in {splits_path} does not match {NPZ_FILENAME}.")

    meta_path = resolved_data_dir / "dataset_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if (
        meta.get("image_size") != IMAGE_SIZE
        or meta.get("channels") != IMAGE_CHANNELS
        or meta.get("dtype") != "uint8"
    ):
        raise ValueError(
            f"Metadata schema mismatch in {meta_path}: "
            f"image_size={meta.get('image_size')}, channels={meta.get('channels')}, dtype={meta.get('dtype')}."
        )

    if "per_class_split_counts" in meta:
        meta_counts = meta["per_class_split_counts"]
        for cls_key, expected_entry in per_class_counts.items():
            actual_entry = meta_counts.get(cls_key)
            if actual_entry is None:
                raise ValueError(f"Missing class '{cls_key}' in {meta_path} per_class_split_counts.")
            for field in ("train", "val", "test", "train_10pct", "total"):
                if actual_entry.get(field) != expected_entry[field]:
                    raise ValueError(
                        f"Class '{cls_key}' count mismatch for '{field}' in {meta_path}: "
                        f"expected {expected_entry[field]}, got {actual_entry.get(field)}."
                    )


def _format_report(report: dict[str, Any]) -> str:
    """Format a concise human-readable verification summary."""
    sha_status = report["sha256"] if report["checksum_verified"] else "SKIPPED"
    counts = report["counts"]
    lines = [
        f"[verify_dataset] Verified: {report['npz_path']}",
        f"  data_dir:  {report['data_dir']}",
        f"  sha256:    {sha_status}",
        f"  companion: {'OK' if report['companion_files_verified'] else 'SKIPPED'}",
        "  shapes:    " + ", ".join(f"{k}={tuple(v)}" for k, v in report["shapes"].items()),
        (
            f"  splits:    total={counts['total']}, train={counts['train']}, "
            f"val={counts['val']}, test={counts['test']}, train_10pct={counts['train_10pct']}"
        ),
        "  per-class:",
    ]
    for cls_entry in report["per_class_split_counts"].values():
        lines.append(
            f"    {cls_entry['label']} ({cls_entry['name']:14s}): "
            f"train={cls_entry['train']}, val={cls_entry['val']}, "
            f"test={cls_entry['test']}, 10pct={cls_entry['train_10pct']}"
        )
    return "\n".join(lines)


def verify_dataset(
    data_dir: str | Path | None = None,
    npz_path: str | Path | None = None,
    verify_checksum: bool = True,
    check_companion_files: bool = True,
    verbose: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Verify checksums, .npz schema, split invariants, and companion files, then return loaded data + report."""
    resolved_data_dir, resolved_npz_path = _resolve_target_paths(data_dir, npz_path)
    _check_required_files(
        resolved_data_dir,
        resolved_npz_path,
        verify_checksum=verify_checksum,
        check_companion_files=check_companion_files,
    )

    actual_sha256 = (
        _verify_checksum(resolved_data_dir, resolved_npz_path) if verify_checksum else None
    )

    npz_data = load_npz_dataset(resolved_npz_path)
    _validate_npz_contents(npz_data)

    per_class_counts = _compute_per_class_counts(
        npz_data["labels"],
        npz_data["train_idx"],
        npz_data["val_idx"],
        npz_data["test_idx"],
        npz_data["train_10pct_idx"],
    )

    if check_companion_files:
        _verify_companion_files(resolved_data_dir, npz_data, per_class_counts)

    report: dict[str, object] = {
        "npz_path": str(resolved_npz_path),
        "data_dir": str(resolved_data_dir),
        "sha256": actual_sha256,
        "checksum_verified": bool(verify_checksum),
        "companion_files_verified": bool(check_companion_files),
        "shapes": {k: list(v.shape) for k, v in npz_data.items()},
        "counts": {
            "total": int(len(npz_data["labels"])),
            "train": int(len(npz_data["train_idx"])),
            "val": int(len(npz_data["val_idx"])),
            "test": int(len(npz_data["test_idx"])),
            "train_10pct": int(len(npz_data["train_10pct_idx"])),
        },
        "per_class_split_counts": per_class_counts,
    }

    if verbose:
        print(_format_report(report))

    return npz_data, report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for dataset verification."""
    parser = argparse.ArgumentParser(
        description="Verify imagenet10_64x64.npz checksums, schema, splits, and companion metadata."
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing data artifacts.")
    parser.add_argument("--npz-path", type=str, default=None, help="Optional path to .npz archive (e.g., local cache).")
    parser.add_argument("--skip-checksum", action="store_true", help="Skip SHA-256 verification against checksums.json.")
    parser.add_argument("--npz-only", action="store_true", help="Skip companion .npy and JSON cross-checks.")
    parser.add_argument("--quiet", action="store_true", help="Suppress summary output.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning 0 on success or 1 on verification failure."""
    args = parse_args(argv)
    try:
        verify_dataset(
            data_dir=args.data_dir,
            npz_path=args.npz_path,
            verify_checksum=not args.skip_checksum,
            check_companion_files=not args.npz_only,
            verbose=not args.quiet,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError, KeyError) as exc:
        print(f"[verify_dataset] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
