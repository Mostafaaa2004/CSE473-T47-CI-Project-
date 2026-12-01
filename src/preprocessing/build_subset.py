"""Core dataset builder: turns raw ImageNet folders into one <200 MB .npz + index files."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.preprocessing.imagenet_io import (
    collect_test_entries,
    collect_train_entries,
    discover_imagenet_paths,
    load_val_ground_truth,
)
from src.preprocessing.splits import (
    make_stratified_subset,
    make_stratified_train_val_split,
    verify_splits,
)
from src.preprocessing.transforms import RESIZE_METHOD, preprocess_image
from src.utils.config import get_classes, get_paths, load_base_config

_BASE_CFG = load_base_config()
CLASSES = get_classes(_BASE_CFG)
EXCLUDED_FILENAMES = list(_BASE_CFG["dataset"]["excluded_filenames"])
IMAGE_CHANNELS = int(_BASE_CFG["dataset"]["image_channels"])
IMAGE_SIZE = int(_BASE_CFG["dataset"]["image_size"])
MAX_NPZ_SIZE_MB = float(_BASE_CFG["dataset"]["max_npz_size_mb"])
MAX_TRAIN_PER_CLASS = int(_BASE_CFG["dataset"]["max_train_per_class"])
NPZ_FILENAME = str(_BASE_CFG["dataset"]["npz_filename"])
SPLIT_SEED = int(_BASE_CFG["splits"]["split_seed"])
TEN_PERCENT_FRACTION = float(_BASE_CFG["splits"]["ten_percent_fraction"])
VAL_FRACTION = float(_BASE_CFG["splits"]["val_fraction"])


def atomic_write(target_path, write_fn):
    """Write to a temp file in the same folder, then swap it into place atomically."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        write_fn(tmp_path)
        os.replace(str(tmp_path), str(target))
    finally:
        # Clean up the temp file if writing failed before os.replace().
        if tmp_path.exists():
            tmp_path.unlink()


def sha256_file(path):
    """Compute a SHA-256 fingerprint so teammates can verify file integrity."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_subset(
    input_root,
    output_dir=None,
    val_gt_path=None,
    max_train_per_class=MAX_TRAIN_PER_CLASS,
):
    """Build imagenet10_64x64.npz, split index files, metadata, and checksums."""
    paths = get_paths()
    out_dir = Path(output_dir).expanduser().resolve() if output_dir else paths["data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Locate raw folders and collect sorted train + official test file lists.
    train_dir, val_dir, auto_gt = discover_imagenet_paths(input_root)
    gt_source = Path(val_gt_path).expanduser().resolve() if val_gt_path else auto_gt

    train_entries, train_skipped = collect_train_entries(
        train_dir, excluded_filenames=EXCLUDED_FILENAMES, max_per_class=max_train_per_class
    )
    val_gt_map = load_val_ground_truth(gt_source, val_dir)
    test_entries, test_skipped = collect_test_entries(
        val_dir, val_gt_map, excluded_filenames=EXCLUDED_FILENAMES
    )

    n_train_pool = len(train_entries)
    n_test = len(test_entries)
    total = n_train_pool + n_test
    if n_train_pool == 0 or n_test == 0:
        raise RuntimeError(f"Empty dataset: train_pool={n_train_pool}, test={n_test}")

    # 2. Pre-allocate ONE uint8 array for all images (train+val first, then official test).
    images = np.empty((total, IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS), dtype=np.uint8)
    labels = np.empty((total,), dtype=np.int64)
    filenames = []
    mode_counts = {}

    for i, (img_path, label, rel_name) in enumerate(train_entries + test_entries):
        # Track original image color modes (RGB, L grayscale, CMYK, etc.) for reporting.
        with Image.open(img_path) as probe:
            mode_counts[probe.mode] = mode_counts.get(probe.mode, 0) + 1
        images[i] = preprocess_image(img_path, target_size=IMAGE_SIZE)
        labels[i] = label
        filenames.append(rel_name)
        if (i + 1) % 2000 == 0 or (i + 1) == total:
            print(f"[build_subset] Processed {i + 1}/{total} images...")

    # 3. Create stratified TRAIN / VAL / 10%-subset splits and verify zero leakage.
    train_idx, val_idx = make_stratified_train_val_split(
        labels[:n_train_pool], val_fraction=VAL_FRACTION, seed=SPLIT_SEED
    )
    test_idx = np.arange(n_train_pool, total, dtype=np.int64)
    train_10pct_idx = make_stratified_subset(
        train_idx, labels, fraction=TEN_PERCENT_FRACTION, seed=SPLIT_SEED
    )
    verify_splits(train_idx, val_idx, test_idx, train_10pct_idx)

    # 4. Save ONE compressed .npz file and verify it stays under 200 MB.
    npz_path = out_dir / NPZ_FILENAME

    def _save_npz(tmp_path):
        # Pass an open binary file handle so NumPy never appends an extra '.npz' suffix.
        with tmp_path.open("wb") as f:
            np.savez_compressed(
                f,
                images=images,
                labels=labels,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                train_10pct_idx=train_10pct_idx,
            )

    atomic_write(npz_path, _save_npz)

    size_mb = npz_path.stat().st_size / (1024.0 * 1024.0)
    if size_mb > MAX_NPZ_SIZE_MB:
        raise RuntimeError(f"Archive is {size_mb:.2f} MB, above limit {MAX_NPZ_SIZE_MB} MB.")

    # 5. Save standalone .npy index files so splits can be loaded without unpacking images.
    for fname, arr in [
        ("train_indices.npy", train_idx),
        ("val_indices.npy", val_idx),
        ("test_indices.npy", test_idx),
        ("train_10pct_indices.npy", train_10pct_idx),
    ]:
        atomic_write(out_dir / fname, lambda tmp, a=arr: _save_npy(tmp, a))

    # 6. Save human-readable splits.json, dataset_meta.json, and checksums.json.
    splits_data = {
        "split_seed": SPLIT_SEED,
        "counts": {
            "total": int(total),
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
            "train_10pct": int(len(train_10pct_idx)),
        },
        "train_idx": train_idx.tolist(),
        "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(),
        "train_10pct_idx": train_10pct_idx.tolist(),
    }
    atomic_write(
        out_dir / "splits.json",
        lambda tmp: tmp.write_text(json.dumps(splits_data, indent=2), encoding="ascii"),
    )

    meta = {
        "image_size": IMAGE_SIZE,
        "channels": IMAGE_CHANNELS,
        "dtype": "uint8",
        "resize_method": RESIZE_METHOD,
        "npz_file": NPZ_FILENAME,
        "npz_size_mb": round(size_mb, 3),
        "split_seed": SPLIT_SEED,
        "excluded_filenames": sorted(list(set(EXCLUDED_FILENAMES))),
        "skipped_excluded": {"train": train_skipped, "test": test_skipped},
        "original_image_modes": mode_counts,
        "filenames": filenames,
    }
    atomic_write(
        out_dir / "dataset_meta.json",
        lambda tmp: tmp.write_text(json.dumps(meta, indent=2), encoding="ascii"),
    )

    checksums = {NPZ_FILENAME: sha256_file(npz_path)}
    atomic_write(
        out_dir / "checksums.json",
        lambda tmp: tmp.write_text(json.dumps(checksums, indent=2), encoding="ascii"),
    )

    print(f"[build_subset] Done! Saved {npz_path.name} ({size_mb:.2f} MB) -> {out_dir}")
    return npz_path, meta


def _save_npy(tmp_path, arr):
    """Save a NumPy array through an open file handle (avoids auto '.npy' suffix)."""
    with tmp_path.open("wb") as f:
        np.save(f, arr)


def run_smoke_test():
    """Test the full builder end-to-end on fake RGB, grayscale, and CMYK images."""
    print("[smoke_test] Building tiny fake ImageNet in a temp folder...")
    tmp_root = Path(tempfile.mkdtemp(prefix="ci_smoke_"))
    try:
        raw_root = tmp_root / "raw_imagenet"
        train_root = raw_root / "ILSVRC" / "Data" / "CLS-LOC" / "train"
        val_root = raw_root / "ILSVRC" / "Data" / "CLS-LOC" / "val"
        out_root = tmp_root / "out_data"
        val_root.mkdir(parents=True, exist_ok=True)

        rng = np.random.RandomState(123)
        csv_rows = []
        val_num = 1

        # Create 20 train images + 5 val images per class (250 total).
        for label, synset, _name in CLASSES:
            cls_dir = train_root / synset
            cls_dir.mkdir(parents=True, exist_ok=True)

            for i in range(20):
                # Mix wide, tall, and square sizes so resize + center-crop gets tested.
                h, w = [(80, 120), (140, 75), (96, 96)][i % 3]
                if i % 5 == 0:
                    # Grayscale ('L') image -> must convert cleanly to RGB.
                    img = Image.fromarray(rng.randint(0, 255, (h, w), dtype=np.uint8), mode="L")
                elif i % 7 == 0:
                    # CMYK image -> must convert cleanly to RGB.
                    img = Image.fromarray(rng.randint(0, 255, (h, w, 4), dtype=np.uint8), mode="CMYK")
                else:
                    img = Image.fromarray(rng.randint(0, 255, (h, w, 3), dtype=np.uint8), mode="RGB")
                img.save(cls_dir / f"{synset}_{i:04d}.JPEG", format="JPEG")

            for _ in range(5):
                img_id = f"ILSVRC2012_val_{val_num:08d}"
                val_num += 1
                arr = rng.randint(0, 255, (90, 110, 3), dtype=np.uint8)
                Image.fromarray(arr, mode="RGB").save(val_root / f"{img_id}.JPEG", format="JPEG")
                csv_rows.append((img_id, f"{synset} 0 0 64 64"))

        # Write Kaggle-style validation answer key CSV.
        with (raw_root / "LOC_val_solution.csv").open("w", encoding="ascii", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["ImageId", "PredictionString"])
            writer.writerows(csv_rows)

        # Run the REAL build_subset() function on our fake dataset.
        npz_path, meta = build_subset(input_root=raw_root, output_dir=out_root)

        # Reload the saved .npz archive and verify every shape, dtype, and file.
        data = np.load(npz_path)
        assert data["images"].shape == (250, IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS)
        assert data["images"].dtype == np.uint8
        assert len(data["train_idx"]) == 180
        assert len(data["val_idx"]) == 20
        assert len(data["test_idx"]) == 50
        assert len(data["train_10pct_idx"]) == 20
        assert meta["original_image_modes"].get("L", 0) > 0
        assert meta["original_image_modes"].get("CMYK", 0) > 0
        assert (out_root / "splits.json").exists()
        assert (out_root / "checksums.json").exists()
        print("[smoke_test] Original modes handled:", meta["original_image_modes"])
        print("SMOKE TEST PASSED")
    finally:
        # Always delete the temp folder even if an assertion fails.
        shutil.rmtree(tmp_root, ignore_errors=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Build 10-class 64x64 ImageNet subset.")
    parser.add_argument("--smoke-test", action="store_true", help="Run local synthetic test.")
    parser.add_argument("--input-root", type=str, default=None, help="Raw ImageNet root path.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output data folder path.")
    parser.add_argument("--val-gt", type=str, default=None, help="Optional val ground-truth path.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.smoke_test:
        run_smoke_test()
        return
    if not args.input_root:
        raise SystemExit("Pass --input-root <path> or --smoke-test.")
    build_subset(input_root=args.input_root, output_dir=args.output_dir, val_gt_path=args.val_gt)


if __name__ == "__main__":
    main()
