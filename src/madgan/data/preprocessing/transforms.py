"""Convert raw images (RGB, grayscale, CMYK, RGBA, P) into uint8 arrays and compute TRAIN stats."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

BICUBIC = getattr(Image, "Resampling", Image).BICUBIC
RESIZE_METHOD = "resize_shorter_side_to_64_then_center_crop_64x64"


def preprocess_image(
    img_path,
    target_size: int = 64,
    channels: int = 3,
    return_mode: bool = False,
):
    """Open one image file once, validate readability, convert to RGB, resize, and center-crop."""
    target_size = int(target_size)
    channels = int(channels)
    with Image.open(img_path) as img:
        orig_mode = img.mode
        img.load()
        img = ImageOps.exif_transpose(img)

        if img.mode != "RGB":
            img = img.convert("RGB")

        width, height = img.size
        if width < height:
            new_w = target_size
            new_h = max(target_size, int(round(height * (target_size / width))))
        else:
            new_h = target_size
            new_w = max(target_size, int(round(width * (target_size / height))))

        img = img.resize((new_w, new_h), resample=BICUBIC)
        left = (new_w - target_size) // 2
        top = (new_h - target_size) // 2
        img = img.crop((left, top, left + target_size, top + target_size))
        arr = np.asarray(img, dtype=np.uint8)

    expected_shape = (target_size, target_size, channels)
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


__all__ = [
    "BICUBIC",
    "RESIZE_METHOD",
    "compute_train_channel_stats",
    "preprocess_image",
]
