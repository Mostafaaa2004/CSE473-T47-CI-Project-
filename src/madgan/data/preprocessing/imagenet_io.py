"""Locate ImageNet folders and collect deterministic sorted image file paths."""

from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from madgan.core.config import get_classes, get_synset_maps, load_base_config

VALID_EXTS = {".jpg", ".jpeg", ".png"}


def _resolve_classes(classes: list[tuple[int, str, str]] | None) -> list[tuple[int, str, str]]:
    if classes is not None:
        return classes
    return get_classes(load_base_config())


def discover_imagenet_paths(
    input_root: str | Path,
    classes: list[tuple[int, str, str]] | None = None,
) -> tuple[Path, Path, Path]:
    """Find the train folder, val folder, and official val label file under ``input_root``."""
    root = Path(input_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Input folder does not exist: {root}")

    resolved_classes = _resolve_classes(classes)
    landmark = resolved_classes[0][1]
    train_dir = None
    for candidate in [
        root / "ILSVRC" / "Data" / "CLS-LOC" / "train",
        root / "Data" / "CLS-LOC" / "train",
        root / "train",
        root,
    ]:
        if (candidate / landmark).is_dir():
            train_dir = candidate
            break

    if train_dir is None:
        raise FileNotFoundError(f"Could not find train folder containing {landmark} under {root}")

    val_dir = None
    for candidate in [
        train_dir.parent / "val",
        root / "ILSVRC" / "Data" / "CLS-LOC" / "val",
        root / "val",
    ]:
        if candidate.is_dir():
            val_dir = candidate
            break

    if val_dir is None:
        raise FileNotFoundError(f"Could not find val folder under {root}")

    val_gt_path = None
    for candidate in [
        root / "LOC_val_solution.csv",
        root / "ILSVRC" / "Annotations" / "CLS-LOC" / "val",
    ]:
        if candidate.exists():
            val_gt_path = candidate
            break

    if val_gt_path is None:
        raise FileNotFoundError(f"Could not find validation ground-truth file under {root}")

    return train_dir, val_dir, val_gt_path


def collect_train_entries(
    train_dir: str | Path,
    excluded_filenames: list[str] | set[str] | None = None,
    max_per_class: int | None = None,
    classes: list[tuple[int, str, str]] | None = None,
) -> tuple[list[tuple[Path, int, str]], int]:
    """Return a sorted list of ``(image_path, label, rel_name)`` for ONLY the configured classes."""
    base_cfg: dict[str, Any] | None = None
    if excluded_filenames is None or max_per_class is None or classes is None:
        base_cfg = load_base_config()

    resolved_classes = classes if classes is not None else get_classes(base_cfg)
    if excluded_filenames is None:
        assert base_cfg is not None
        excluded_set = set(base_cfg["dataset"]["excluded_filenames"])
    else:
        excluded_set = set(excluded_filenames)
    if max_per_class is None:
        assert base_cfg is not None
        max_per_class = int(base_cfg["dataset"]["max_train_per_class"])

    entries: list[tuple[Path, int, str]] = []
    skipped_count = 0

    for label, synset, _name in resolved_classes:
        cls_dir = Path(train_dir) / synset
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {cls_dir}")

        files = [
            p
            for p in sorted(cls_dir.iterdir())
            if p.is_file() and p.suffix.lower() in VALID_EXTS
        ]

        kept_for_class = 0
        for p in files:
            if p.name in excluded_set:
                skipped_count += 1
                continue
            entries.append((p, label, f"{synset}/{p.name}"))
            kept_for_class += 1
            if max_per_class is not None and kept_for_class >= max_per_class:
                break

    return entries, skipped_count


def load_val_ground_truth(
    val_gt_path: str | Path,
    val_dir: str | Path,
    synset_to_label: dict[str, int] | None = None,
) -> dict[str, int]:
    """Read official ILSVRC-2012 val labels and keep ONLY the configured classes."""
    gt_path = Path(val_gt_path).expanduser().resolve()
    v_dir = Path(val_dir)
    if synset_to_label is None:
        synset_to_label, _, _ = get_synset_maps(load_base_config())

    stem_to_name = {
        p.stem: p.name
        for p in sorted(v_dir.iterdir())
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    }

    val_labels: dict[str, int] = {}

    if gt_path.is_file() and gt_path.suffix.lower() == ".csv":
        with gt_path.open("r", encoding="ascii", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                image_id = (row.get("ImageId") or "").strip()
                pred_str = (row.get("PredictionString") or "").strip()
                if not image_id or not pred_str:
                    continue
                synset = pred_str.split()[0]
                if synset in synset_to_label and image_id in stem_to_name:
                    val_labels[stem_to_name[image_id]] = synset_to_label[synset]
        return val_labels

    if gt_path.is_dir():
        for xml_file in sorted(gt_path.glob("*.xml")):
            tree = ET.parse(xml_file)
            obj_name = tree.find(".//object/name")
            if obj_name is None or not obj_name.text:
                continue
            synset = obj_name.text.strip()
            if synset in synset_to_label and xml_file.stem in stem_to_name:
                val_labels[stem_to_name[xml_file.stem]] = synset_to_label[synset]
        return val_labels

    if gt_path.is_file() and gt_path.suffix.lower() == ".txt":
        raise ValueError(
            f"Unsupported .txt validation ground truth ({gt_path}): "
            "ILSVRC2012_validation_ground_truth.txt stores 1..1000 integer IDs without synset names. "
            "Provide Kaggle's LOC_val_solution.csv or the CLS-LOC XML annotations directory instead."
        )

    raise ValueError(f"Unsupported validation ground-truth source: {gt_path}")


def collect_test_entries(
    val_dir: str | Path,
    val_gt_map: dict[str, int],
    excluded_filenames: list[str] | set[str] | None = None,
) -> tuple[list[tuple[Path, int, str]], int]:
    """Return sorted ``(image_path, label, filename)`` tuples for the official TEST images."""
    if excluded_filenames is None:
        excluded_set = set(load_base_config()["dataset"]["excluded_filenames"])
    else:
        excluded_set = set(excluded_filenames)

    entries: list[tuple[Path, int, str]] = []
    skipped_count = 0

    for filename in sorted(val_gt_map.keys()):
        if filename in excluded_set:
            skipped_count += 1
            continue
        label = val_gt_map[filename]
        entries.append((Path(val_dir) / filename, label, filename))

    return entries, skipped_count


__all__ = [
    "VALID_EXTS",
    "collect_test_entries",
    "collect_train_entries",
    "discover_imagenet_paths",
    "load_val_ground_truth",
]
