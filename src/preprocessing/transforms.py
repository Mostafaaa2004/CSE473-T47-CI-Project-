# Small module: convert any raw image (RGB, grayscale, CMYK) into a 64x64x3 uint8 array.

import numpy as np
from PIL import Image, ImageOps

from src.utils.config import load_base_config

_BASE_CFG = load_base_config()
IMAGE_SIZE = int(_BASE_CFG["dataset"]["image_size"])
IMAGE_CHANNELS = int(_BASE_CFG["dataset"]["image_channels"])

# Works on both Pillow 9.0 (laptop) and Pillow 10+ (Kaggle/Colab).
BICUBIC = getattr(Image, "Resampling", Image).BICUBIC
RESIZE_METHOD = "resize_shorter_side_to_64_then_center_crop_64x64"


def preprocess_image(img_path, target_size=IMAGE_SIZE):
    """Open one image file, make it RGB, resize shorter side, and center-crop."""
    # 'with' automatically closes the image file after reading so we don't leak file handles.
    with Image.open(img_path) as img:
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

    # Safety check: crash early if anything produced the wrong shape.
    expected_shape = (target_size, target_size, IMAGE_CHANNELS)
    if arr.shape != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}, got {arr.shape} for {img_path}")

    return arr