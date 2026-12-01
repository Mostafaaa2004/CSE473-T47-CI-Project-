# Small module: locate ImageNet folders and collect sorted image file paths.
import csv
import xml.etree.ElementTree as ET
from pathlib import Path

from src.utils.config import get_classes, get_synset_maps, load_base_config

_BASE_CFG = load_base_config()
CLASSES = get_classes(_BASE_CFG)
SYNSET_TO_LABEL, _, _ = get_synset_maps(_BASE_CFG)
EXCLUDED_FILENAMES = list(_BASE_CFG["dataset"]["excluded_filenames"])
MAX_TRAIN_PER_CLASS = int(_BASE_CFG["dataset"]["max_train_per_class"])
# Only accept real image extensions (skip hidden OS files or stray text files).
VALID_EXTS = {".jpg", ".jpeg", ".png"}


def discover_imagenet_paths(input_root):
    """Find the train folder, val folder, and official val label file under input_root."""
    root = Path(input_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Input folder does not exist: {root}")

    # Use class 0's synset folder ('n01860187') as a landmark to locate train/.
    landmark = CLASSES[0][1]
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

    # On Kaggle, val/ sits right next to train/ inside CLS-LOC/.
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

    # Official Kaggle validation ground truth is usually LOC_val_solution.csv (or XML dir).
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
    train_dir,
    excluded_filenames=EXCLUDED_FILENAMES,
    max_per_class=MAX_TRAIN_PER_CLASS,
):
    """Return a sorted list of (image_path, label, rel_name) for ONLY our 10 classes."""
    # Convert list to a set so checking 'if name in excluded_set' is instant.
    excluded_set = set(excluded_filenames)
    entries = []
    skipped_count = 0

    for label, synset, _name in CLASSES:
        cls_dir = Path(train_dir) / synset
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {cls_dir}")

        # Sort alphabetically so every machine reads images in the exact same order.
        files = [
            p for p in sorted(cls_dir.iterdir())
            if p.is_file() and p.suffix.lower() in VALID_EXTS
        ]

        kept_for_class = 0
        for p in files:
            # Skip any offensive/corrupt image listed in config.EXCLUDED_FILENAMES.
            if p.name in excluded_set:
                skipped_count += 1
                continue
            entries.append((p, label, f"{synset}/{p.name}"))
            kept_for_class += 1
            if max_per_class is not None and kept_for_class >= max_per_class:
                break

    return entries, skipped_count
def load_val_ground_truth(val_gt_path, val_dir):
    """Read official ILSVRC-2012 val labels and keep ONLY our 10 classes.

    Returns a dict: {filename_in_val_dir: label_int (0..9)}.
    """
    gt_path = Path(val_gt_path).expanduser().resolve()
    val_dir = Path(val_dir)

    # Map image stem ('ILSVRC2012_val_00000001') -> actual filename ('ILSVRC2012_val_00000001.JPEG').
    stem_to_name = {
        p.stem: p.name
        for p in sorted(val_dir.iterdir())
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    }

    val_labels = {}

    if gt_path.is_file() and gt_path.suffix.lower() == ".csv":
        # Kaggle CSV: first word of PredictionString is the class synset ID.
        with gt_path.open("r", encoding="ascii", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                image_id = (row.get("ImageId") or "").strip()
                pred_str = (row.get("PredictionString") or "").strip()
                if not image_id or not pred_str:
                    continue
                synset = pred_str.split()[0]
                if synset in SYNSET_TO_LABEL and image_id in stem_to_name:
                    val_labels[stem_to_name[image_id]] = SYNSET_TO_LABEL[synset]
        return val_labels

    if gt_path.is_dir():
        # Backup: official XML annotation folder (one .xml file per val image).
        for xml_file in sorted(gt_path.glob("*.xml")):
            tree = ET.parse(xml_file)
            obj_name = tree.find(".//object/name")
            if obj_name is None or not obj_name.text:
                continue
            synset = obj_name.text.strip()
            if synset in SYNSET_TO_LABEL and xml_file.stem in stem_to_name:
                val_labels[stem_to_name[xml_file.stem]] = SYNSET_TO_LABEL[synset]
        return val_labels

    if gt_path.is_file() and gt_path.suffix.lower() == ".txt":
        raise ValueError(
            f"Unsupported .txt validation ground truth ({gt_path}): "
            "ILSVRC2012_validation_ground_truth.txt stores 1..1000 integer IDs without synset names. "
            "Provide Kaggle's LOC_val_solution.csv or the CLS-LOC XML annotations directory instead."
        )

    raise ValueError(f"Unsupported validation ground-truth source: {gt_path}")


def collect_test_entries(val_dir, val_gt_map, excluded_filenames=EXCLUDED_FILENAMES):
    """Return sorted (image_path, label, filename) tuples for the official TEST images."""
    excluded_set = set(excluded_filenames)
    entries = []
    skipped_count = 0

    # Sort filenames alphabetically so TEST order is always identical across machines.
    for filename in sorted(val_gt_map.keys()):
        if filename in excluded_set:
            skipped_count += 1
            continue
        label = val_gt_map[filename]
        entries.append((Path(val_dir) / filename, label, filename))

    return entries, skipped_count
