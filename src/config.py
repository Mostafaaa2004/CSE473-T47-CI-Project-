import os
from pathlib import Path
# Shared settings for Team T47 (CSE473). Every teammate imports from here.

# Each row keeps (label_number, imagenet_folder_id, readable_name) glued together.
CLASSES = [
    (0, "n01860187", "black swan"),
    (1, "n02110063", "malamute"),
    (2, "n02110185", "Siberian husky"),
    (3, "n02138441", "meerkat"),
    (4, "n02397096", "warthog"),
    (5, "n03492542", "hard disc"),
    (6, "n03595614", "jersey"),
    (7, "n03662601", "lifeboat"),
    (8, "n07248320", "book jacket"),
    (9, "n13037406", "gyromitra"),
]

# Count automatically instead of hard-coding 10 in multiple places.
NUM_CLASSES = len(CLASSES)

# Instant lookup tables so no script needs to loop through CLASSES manually.
SYNSET_TO_LABEL = {synset: label for label, synset, name in CLASSES}
LABEL_TO_SYNSET = {label: synset for label, synset, name in CLASSES}
LABEL_TO_NAME = {label: name for label, synset, name in CLASSES}


# --- Image & dataset rules ---
IMAGE_SIZE = 64
IMAGE_CHANNELS = 3
# Shrink shorter side to 64 (no squishing), then crop a 64x64 square from the center.
RESIZE_METHOD = "resize_shorter_side_to_64_then_center_crop_64x64"
MAX_TRAIN_PER_CLASS = 1300
MAX_NPZ_SIZE_MB = 200.0
NPZ_FILENAME = "imagenet10_64x64.npz"

# If any offensive/corrupt photo is deleted, list its exact filename here so rebuilds match.
EXCLUDED_FILENAMES = []

# --- Random seeds & split fractions ---
# Fixed seed so TRAIN/VAL split and the 10% labelled subset never change across runs.
SPLIT_SEED = 47
VAL_FRACTION = 0.10
TEN_PERCENT_FRACTION = 0.10

# Training seeds: 1 seed for 100%-label runs, 3 different seeds for 10%-label repeats.
BASE_TRAIN_SEED = 47
TEN_PERCENT_SEEDS = [47, 147, 247]

# --- Shared fairness rules for Part B image classifiers ---
# Every classifier trained on images imports these exact same settings.
AUGMENTATION_CFG = {
    "random_horizontal_flip_p": 0.5,
    "random_crop_size": IMAGE_SIZE,
    "random_crop_padding": 4,
    "color_jitter_brightness": 0.15,
    "color_jitter_contrast": 0.15,
    "color_jitter_saturation": 0.15,
}

MAX_CLASSIFIER_STEPS = 4000
MAX_TRIALS_PER_MODEL = 8
EARLY_STOPPING_PATIENCE = 7
EARLY_STOPPING_MIN_DELTA = 1e-4

# --- Shared folder & file paths ---
# Default folder name on shared Google Drive when running inside Colab.
DEFAULT_COLAB_DRIVE_ROOT = "/content/drive/MyDrive/CSE473_T47_CI_Project"


def get_paths(project_root=None):
    """Return all standard project paths for local, Kaggle, or Google Drive."""
    if project_root is not None:
        # Use the folder explicitly passed by the caller (for example Drive root).
        root = Path(project_root).expanduser().resolve()
    elif os.environ.get("CI_PROJECT_ROOT"):
        # Or use the CI_PROJECT_ROOT environment variable if set in Colab.
        root = Path(os.environ["CI_PROJECT_ROOT"]).expanduser().resolve()
    else:
        # Default: go up 2 levels from <root>/src/config.py to find <root>.
        root = Path(__file__).resolve().parent.parent

    data_dir = root / "data"
    results_dir = root / "results"

    return {
        "root": root,
        "data_dir": data_dir,
        "results_dir": results_dir,
        "npz_path": data_dir / NPZ_FILENAME,
        "splits_json_path": data_dir / "splits.json",
        "meta_json_path": data_dir / "dataset_meta.json",
        "checksum_path": data_dir / "checksums.json",
        "train_idx_path": data_dir / "train_indices.npy",
        "val_idx_path": data_dir / "val_indices.npy",
        "test_idx_path": data_dir / "test_indices.npy",
        "train_10pct_idx_path": data_dir / "train_10pct_indices.npy",
    }