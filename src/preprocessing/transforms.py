"""Convert raw images (RGB, grayscale, CMYK, RGBA, P) into 64x64x3 uint8 arrays and compute TRAIN stats."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

from src.utils.config import load_base_config

_BASE_CFG = load_base_config()
IMAGE_SIZE = int(_BASE_CFG["dataset"]["image_size"])
IMAGE_CHANNELS = int(_BASE_CFG["dataset"]["image_channels"])

# Works on both Pillow 9.0 (laptop) and Pillow 10+ (Kaggle/Colab).
BICUBIC = getattr(Image, "Resampling", Image).BICUBIC
RESIZE_METHOD = "resize_shorter_side_to_64_then_center_crop_64x64"


def preprocess_image(img_path, target_size=IMAGE_SIZE, return_mode=False):
    """Open one image file once, validate readability, convert to RGB, resize, and center-crop.

    When ``return_mode=True``, returns ``(arr, orig_mode)`` so callers do not need to open
    the image twice to record original color modes.
    """
    with Image.open(img_path) as img:
        orig_mode = img.mode
        # Force full pixel decode inside try/except callers so truncated JPEGs fail immediately.
        img.load()

        # Step 1: Fix sideways photos if the file has an EXIF rotation tag.
        img = ImageOps.exif_transpose(img)

        # Step 2: Convert grayscale ('L'), 'CMYK', 'RGBA', or palette ('P') to 3-channel RGB.
        if img.mode != "RGB":
            img = img.convert("RGB")

        width, height = img.size

        # Step 3: Scale so the shorter side equals target_size (no stretching/squishing).
        if width < height:
            new_w = target_size
            new_h = max(target_size, int(round(height * (target_size / width))))
        else:
            new_h = target_size
            new_w = max(target_size, int(round(width * (target_size / height))))

        img = img.resize((new_w, new_h), resample=BICUBIC)

        # Step 4: Cut a target_size x target_size square from the exact center.
        left = (new_w - target_size) // 2
        top = (new_h - target_size) // 2
        img = img.crop((left, top, left + target_size, top + target_size))

        # Step 5: Turn the PIL image into a NumPy uint8 array (values 0..255).
        arr = np.asarray(img, dtype=np.uint8)

    expected_shape = (target_size, target_size, IMAGE_CHANNELS)
    if arr.shape != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}, got {arr.shape} for {img_path}")

    if return_mode:
        return arr, orig_mode
    return arr


def compute_train_channel_stats(images, train_idx) -> tuple[list[float], list[float]]:
    """Compute per-channel [R, G, B] mean and std in [0, 1] strictly on TRAIN indices."""
    idx = np.asarray(train_idx, dtype=np.int64)
    if idx.size == 0:
        raise ValueError("train_idx must be non-empty when computing channel stats.")
    train_imgs = np.asarray(images)[idx].astype(np.float64) / 255.0
    mean = train_imgs.mean(axis=(0, 1, 2))
    std = train_imgs.std(axis=(0, 1, 2))
    return [float(x) for x in mean], [float(x) for x in std]
