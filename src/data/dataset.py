# In-memory dataset loader, shared augmentation, and PyTorch DataLoader builders.

from pathlib import Path

import numpy as np

from src.utils.config import load_base_config

_BASE_CFG = load_base_config()
AUGMENTATION_CFG = dict(_BASE_CFG["augmentation"])
BASE_TRAIN_SEED = int(_BASE_CFG["splits"]["base_train_seed"])

# PyTorch and torchvision are available in Colab; allow non-torch helpers to run anywhere.
try:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    _BASE_DATASET = Dataset
except ImportError:
    torch = None
    DataLoader = None
    transforms = None
    _BASE_DATASET = object


def load_npz_dataset(npz_path):
    """Load the single compressed .npz file completely into RAM once per session."""
    path = Path(npz_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Dataset archive not found: {path}")

    # Using 'with np.load(...)' closes the zip handle after copying arrays into RAM.
    with np.load(path) as data:
        return {
            "images": data["images"],
            "labels": data["labels"],
            "train_idx": data["train_idx"],
            "val_idx": data["val_idx"],
            "test_idx": data["test_idx"],
            "train_10pct_idx": data["train_10pct_idx"],
        }


def uint8_hwc_to_float_chw(img_hwc):
    """Convert one (64, 64, 3) uint8 image (0..255) to (3, 64, 64) float32 (0.0..1.0)."""
    # PyTorch conv layers expect channels first: (C, H, W) instead of (H, W, C).
    arr = np.transpose(img_hwc, (2, 0, 1))
    # np.ascontiguousarray ensures PyTorch can wrap the memory buffer without warnings.
    return np.ascontiguousarray(arr, dtype=np.float32) / 255.0


def build_train_augmentation():
    """Build the ONE shared image augmentation pipeline used by all Part B classifiers."""
    if transforms is None:
        raise ImportError("torchvision is required to build image augmentations.")

    return transforms.Compose([
        # Start from the uint8 (H, W, C) array stored in RAM.
        transforms.ToPILImage(),
        transforms.RandomCrop(
            AUGMENTATION_CFG["random_crop_size"],
            padding=AUGMENTATION_CFG["random_crop_padding"],
            padding_mode=AUGMENTATION_CFG.get("random_crop_padding_mode", "reflect"),
        ),
        transforms.RandomHorizontalFlip(p=AUGMENTATION_CFG["random_horizontal_flip_p"]),
        transforms.ColorJitter(
            brightness=AUGMENTATION_CFG["color_jitter_brightness"],
            contrast=AUGMENTATION_CFG["color_jitter_contrast"],
            saturation=AUGMENTATION_CFG["color_jitter_saturation"],
        ),
        # Converts PIL image to float32 tensor (3, 64, 64) scaled to 0.0..1.0.
        transforms.ToTensor(),
    ])


class ImageNet10Dataset(_BASE_DATASET):
    """PyTorch Dataset backed directly by the in-RAM NumPy arrays and split indices."""

    def __init__(self, images, labels, indices, transform=None):
        self.images = images
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        row = self.indices[pos]
        img_hwc = self.images[row]
        label = int(self.labels[row])

        if self.transform is not None:
            img_tensor = self.transform(img_hwc)
        else:
            img_tensor = torch.from_numpy(uint8_hwc_to_float_chw(img_hwc))

        return img_tensor, label


def make_dataloaders(
    npz_data,
    batch_size=128,
    label_mode="100pct",
    augment_train=False,
    seed=BASE_TRAIN_SEED,
    num_workers=2,
):
    """Create TRAIN, VAL, and TEST DataLoaders from the in-RAM npz_data dict.

    label_mode='100pct' uses all TRAIN images (~11,700); '10pct' uses the fixed 10% slice.
    augment_train=False for Autoencoder/latent extraction; True for Part B image classifiers.
    """
    if torch is None:
        raise ImportError("PyTorch is required to create DataLoaders.")

    if label_mode == "100pct":
        train_indices = npz_data["train_idx"]
    elif label_mode == "10pct":
        train_indices = npz_data["train_10pct_idx"]
    else:
        raise ValueError(f"label_mode must be '100pct' or '10pct', got {label_mode!r}")

    train_transform = build_train_augmentation() if augment_train else None

    train_ds = ImageNet10Dataset(
        npz_data["images"], npz_data["labels"], train_indices, transform=train_transform
    )
    # Never augment VAL or TEST so evaluations measure clean real photos.
    val_ds = ImageNet10Dataset(
        npz_data["images"], npz_data["labels"], npz_data["val_idx"], transform=None
    )
    test_ds = ImageNet10Dataset(
        npz_data["images"], npz_data["labels"], npz_data["test_idx"], transform=None
    )

    # Seeded generator keeps mini-batch shuffle order reproducible across teammates.
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    return {"train": train_loader, "val": val_loader, "test": test_loader}
