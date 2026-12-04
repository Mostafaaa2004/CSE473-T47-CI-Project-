"""Core dataset builder: turns raw ImageNet folders into one <200 MB .npz + index files."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from madgan.core.config import get_classes, get_paths, get_synset_maps, load_base_config
from madgan.core.io import atomic_write_file as atomic_write
from madgan.core.io import sha256_file
from madgan.data.preprocessing.imagenet_io import (
    collect_test_entries,
    collect_train_entries,
    discover_imagenet_paths,
    load_val_ground_truth,
)
from madgan.data.preprocessing.splits import (
    make_stratified_subset,
    make_stratified_train_val_split,
    verify_splits,
)
from madgan.data.preprocessing.transforms import (
    RESIZE_METHOD,
    compute_train_channel_stats,
    preprocess_image,
)


def _build_per_class_split_counts(
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    train_10pct_idx: np.ndarray,
    classes: list[tuple[int, str, str]],
) -> dict[str, dict[str, Any]]:
    """Build Table 1.1 per-class counts across TRAIN, VAL, TEST, and TRAIN 10%."""
    counts: dict[str, dict[str, Any]] = {}
    for label, synset, name in classes:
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


def _save_npy(tmp_path: Path, arr: np.ndarray) -> None:
    """Save a NumPy array through an open file handle (avoids auto '.npy' suffix)."""
    with tmp_path.open("wb") as f:
        np.save(f, arr)


def build_subset(
    input_root: str | Path,
    output_dir: str | Path | None = None,
    val_gt_path: str | Path | None = None,
    max_train_per_class: int | None = None,
    base_cfg: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Build ``imagenet10_64x64.npz``, split index files, Table 1.1 metadata, and checksums."""
    cfg = base_cfg if base_cfg is not None else load_base_config()
    classes = get_classes(cfg)
    synset_to_label, _, _ = get_synset_maps(cfg)
    excluded_filenames = list(cfg["dataset"]["excluded_filenames"])
    image_channels = int(cfg["dataset"]["image_channels"])
    image_size = int(cfg["dataset"]["image_size"])
    max_npz_size_mb = float(cfg["dataset"]["max_npz_size_mb"])
    npz_filename = str(cfg["dataset"]["npz_filename"])
    split_seed = int(cfg["splits"]["split_seed"])
    ten_pct_fraction = float(cfg["splits"]["ten_percent_fraction"])
    val_fraction = float(cfg["splits"]["val_fraction"])
    max_per_cls = (
        int(max_train_per_class)
        if max_train_per_class is not None
        else int(cfg["dataset"]["max_train_per_class"])
    )

    paths = get_paths()
    out_dir = Path(output_dir).expanduser().resolve() if output_dir else paths["data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    train_dir, val_dir, auto_gt = discover_imagenet_paths(input_root, classes=classes)
    gt_source = Path(val_gt_path).expanduser().resolve() if val_gt_path else auto_gt

    train_entries, train_skipped = collect_train_entries(
        train_dir,
        excluded_filenames=excluded_filenames,
        max_per_class=max_per_cls,
        classes=classes,
    )
    val_gt_map = load_val_ground_truth(
        gt_source,
        val_dir,
        synset_to_label=synset_to_label,
    )
    test_entries, test_skipped = collect_test_entries(
        val_dir,
        val_gt_map,
        excluded_filenames=excluded_filenames,
    )

    tagged_entries = [(entry, "train_pool") for entry in train_entries] + [
        (entry, "test") for entry in test_entries
    ]
    total_candidates = len(tagged_entries)
    valid_images: list[np.ndarray] = []
    valid_labels: list[int] = []
    filenames: list[str] = []
    rejected_files: list[dict[str, object]] = []
    mode_counts: dict[str, int] = {}
    converted_modes_by_class: dict[str, dict[str, int]] = {
        str(label): {} for label, _, _ in classes
    }
    n_train_pool = 0
    n_test = 0

    for i, ((img_path, label, rel_name), split_pool) in enumerate(tagged_entries):
        try:
            arr, orig_mode = preprocess_image(
                img_path,
                target_size=image_size,
                channels=image_channels,
                return_mode=True,
            )
        except Exception as exc:
            rejected_files.append(
                {
                    "filename": rel_name,
                    "label": int(label),
                    "split_pool": split_pool,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        valid_images.append(arr)
        valid_labels.append(int(label))
        filenames.append(rel_name)
        mode_counts[orig_mode] = mode_counts.get(orig_mode, 0) + 1
        cls_modes = converted_modes_by_class[str(int(label))]
        cls_modes[orig_mode] = cls_modes.get(orig_mode, 0) + 1

        if split_pool == "train_pool":
            n_train_pool += 1
        else:
            n_test += 1

        if (i + 1) % 2000 == 0 or (i + 1) == total_candidates:
            print(f"[build_subset] Processed {i + 1}/{total_candidates} candidate images...")

    if n_train_pool == 0 or n_test == 0:
        raise RuntimeError(
            f"Empty dataset after filtering corrupt images: train_pool={n_train_pool}, test={n_test}"
        )

    images = np.stack(valid_images, axis=0).astype(np.uint8)
    labels = np.asarray(valid_labels, dtype=np.int64)
    total = len(labels)

    num_classes = len(classes)
    train_idx, val_idx = make_stratified_train_val_split(
        labels[:n_train_pool],
        val_fraction=val_fraction,
        seed=split_seed,
        num_classes=num_classes,
    )
    test_idx = np.arange(n_train_pool, total, dtype=np.int64)
    train_10pct_idx = make_stratified_subset(
        train_idx,
        labels,
        fraction=ten_pct_fraction,
        seed=split_seed,
        num_classes=num_classes,
    )
    verify_splits(train_idx, val_idx, test_idx, train_10pct_idx)

    npz_path = out_dir / npz_filename

    def _save_npz(tmp_path: Path) -> None:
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
    if size_mb > max_npz_size_mb:
        raise RuntimeError(f"Archive is {size_mb:.2f} MB, above limit {max_npz_size_mb} MB.")

    for fname, arr in [
        ("train_indices.npy", train_idx),
        ("val_indices.npy", val_idx),
        ("test_indices.npy", test_idx),
        ("train_10pct_indices.npy", train_10pct_idx),
    ]:
        atomic_write(out_dir / fname, lambda tmp, a=arr: _save_npy(tmp, a))

    splits_data = {
        "split_seed": split_seed,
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

    train_mean, train_std = compute_train_channel_stats(images, train_idx)
    per_class_counts = _build_per_class_split_counts(
        labels, train_idx, val_idx, test_idx, train_10pct_idx, classes=classes
    )
    total_non_rgb = sum(cnt for mode, cnt in mode_counts.items() if mode != "RGB")

    meta = {
        "image_size": image_size,
        "channels": image_channels,
        "dtype": "uint8",
        "resize_method": RESIZE_METHOD,
        "npz_file": npz_filename,
        "npz_size_mb": round(size_mb, 3),
        "split_seed": split_seed,
        "excluded_filenames": sorted(list(set(excluded_filenames))),
        "skipped_excluded": {"train": train_skipped, "test": test_skipped},
        "rejected_count": len(rejected_files),
        "rejected_files": rejected_files,
        "original_image_modes": mode_counts,
        "total_non_rgb_converted": int(total_non_rgb),
        "converted_modes_by_class": converted_modes_by_class,
        "per_class_split_counts": per_class_counts,
        "train_channel_mean": [round(v, 6) for v in train_mean],
        "train_channel_std": [round(v, 6) for v in train_std],
        "filenames": filenames,
    }
    atomic_write(
        out_dir / "dataset_meta.json",
        lambda tmp: tmp.write_text(json.dumps(meta, indent=2), encoding="ascii"),
    )

    checksums = {npz_filename: sha256_file(npz_path)}
    atomic_write(
        out_dir / "checksums.json",
        lambda tmp: tmp.write_text(json.dumps(checksums, indent=2), encoding="ascii"),
    )

    print(
        f"[build_subset] Done! Saved {npz_path.name} ({size_mb:.2f} MB, "
        f"rejected={len(rejected_files)}) -> {out_dir}"
    )
    return npz_path, meta


def run_smoke_test() -> None:
    """Test the full builder end-to-end on RGB, grayscale, CMYK, and corrupt JPEG files."""
    cfg = load_base_config()
    classes = get_classes(cfg)
    image_size = int(cfg["dataset"]["image_size"])
    image_channels = int(cfg["dataset"]["image_channels"])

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

        for label, synset, _name in classes:
            cls_dir = train_root / synset
            cls_dir.mkdir(parents=True, exist_ok=True)

            if label == 0:
                (cls_dir / f"{synset}_corrupt.JPEG").write_bytes(b"NOT_A_VALID_JPEG_FILE")

            for i in range(20):
                h, w = [(80, 120), (140, 75), (96, 96)][i % 3]
                if i % 5 == 0:
                    img = Image.fromarray(rng.randint(0, 255, (h, w), dtype=np.uint8), mode="L")
                elif i % 7 == 0:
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

        with (raw_root / "LOC_val_solution.csv").open("w", encoding="ascii", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["ImageId", "PredictionString"])
            writer.writerows(csv_rows)

        npz_path, meta = build_subset(input_root=raw_root, output_dir=out_root, base_cfg=cfg)

        data = np.load(npz_path)
        assert data["images"].shape == (250, image_size, image_size, image_channels)
        assert data["images"].dtype == np.uint8
        assert len(data["train_idx"]) == 180
        assert len(data["val_idx"]) == 20
        assert len(data["test_idx"]) == 50
        assert len(data["train_10pct_idx"]) == 20
        assert meta["rejected_count"] == 1
        assert meta["rejected_files"][0]["filename"].endswith("_corrupt.JPEG")
        assert meta["original_image_modes"].get("L", 0) > 0
        assert meta["original_image_modes"].get("CMYK", 0) > 0
        assert len(meta["per_class_split_counts"]) == 10
        assert len(meta["train_channel_mean"]) == 3
        assert all(0.0 <= v <= 1.0 for v in meta["train_channel_mean"])
        assert (out_root / "splits.json").exists()
        assert (out_root / "checksums.json").exists()
        print("[smoke_test] Original modes handled:", meta["original_image_modes"])
        print("SMOKE TEST PASSED")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build 10-class 64x64 ImageNet subset.")
    parser.add_argument("--smoke-test", action="store_true", help="Run local synthetic test.")
    parser.add_argument("--input-root", type=str, default=None, help="Raw ImageNet root path.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output data folder path.")
    parser.add_argument("--val-gt", type=str, default=None, help="Optional val ground-truth path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        run_smoke_test()
        return
    if not args.input_root:
        raise SystemExit("Pass --input-root <path> or --smoke-test.")
    build_subset(input_root=args.input_root, output_dir=args.output_dir, val_gt_path=args.val_gt)


__all__ = ["atomic_write", "build_subset", "main", "parse_args", "run_smoke_test", "sha256_file"]

if __name__ == "__main__":
    main()
