"""Reusable dataset visualization helpers with strict split leakage guards."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from madgan.core.config import get_synset_maps
from madgan.core.io import atomic_write_file
from madgan.data.dataset import load_npz_dataset

_VALID_SPLITS = ("train", "train_10pct", "val", "test")


def _is_notebook_environment() -> bool:
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is None:
            return False
        return type(ip).__name__ in {"ZMQInteractiveShell", "Shell"}
    except Exception:
        return False


def _resolve_npz_mapping(data: Any) -> Mapping[str, np.ndarray]:
    if hasattr(data, "npz_data"):
        return data.npz_data
    if isinstance(data, Mapping):
        return data
    if isinstance(data, (str, Path)):
        return load_npz_dataset(data, cache=True)
    raise TypeError(
        f"Expected ImageNet10DataModule, dict/mapping, or .npz path, got {type(data).__name__}"
    )


def _resolve_class_names(
    class_names: Mapping[int, str] | Sequence[str] | None,
    labels: Sequence[int],
) -> dict[int, str]:
    if isinstance(class_names, Mapping):
        return {int(k): str(v) for k, v in class_names.items()}
    if isinstance(class_names, Sequence) and not isinstance(class_names, (str, bytes)):
        return {idx: str(name) for idx, name in enumerate(class_names)}
    try:
        _, _, default_map = get_synset_maps()
    except Exception:
        default_map = {}
    return {int(lbl): default_map.get(int(lbl), f"class_{int(lbl)}") for lbl in labels}


def _decode_image_for_display(item: Any) -> tuple[np.ndarray, int, int, str]:
    if isinstance(item, (bytes, bytearray, np.bytes_)):
        with Image.open(io.BytesIO(bytes(item))) as im:
            w, h = im.size
            mode = im.mode
            vis = np.asarray(im.convert("RGB"))
        return vis, int(w), int(h), str(mode)

    arr = np.asarray(item)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    h, w = int(arr.shape[0]), int(arr.shape[1])
    ch = int(arr.shape[2]) if arr.ndim == 3 else 1
    mode = f"{arr.dtype} ({ch}ch)"
    if arr.dtype == np.uint8:
        return arr, w, h, mode
    return np.clip(arr, 0.0, 1.0), w, h, mode


def preview(
    data: Any,
    *,
    split: str = "train",
    samples_per_class: int = 1,
    allow_test: bool = False,
    seed: int | None = None,
    class_names: Mapping[int, str] | Sequence[str] | None = None,
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> Any:
    """Display or save a split-safe per-class preview grid from ``data``.

    Returns the Matplotlib ``Figure`` when ``show=False``, or ``None`` when
    displayed inline/interactively with ``show=True``.
    """
    if split not in _VALID_SPLITS:
        raise ValueError(f"split must be one of {_VALID_SPLITS}, got {split!r}")
    if split == "test" and not allow_test:
        raise PermissionError(
            "TEST split access is guarded to prevent data leakage. "
            "Pass allow_test=True only for final inspection."
        )
    if int(samples_per_class) < 1:
        raise ValueError(f"samples_per_class must be >= 1, got {samples_per_class!r}")

    npz = _resolve_npz_mapping(data)
    idx_key = f"{split}_idx"
    if idx_key not in npz:
        raise KeyError(f"Split index array {idx_key!r} not found in dataset.")

    images = npz["images"]
    labels = np.asarray(npz["labels"], dtype=np.int64)
    split_idx = np.asarray(npz[idx_key], dtype=np.int64)
    split_labels = labels[split_idx]
    unique_labels = sorted(int(c) for c in np.unique(split_labels))
    name_map = _resolve_class_names(class_names, unique_labels)

    n_classes = len(unique_labels)
    spc = int(samples_per_class)
    if spc == 1:
        ncols = min(5, max(1, n_classes))
        nrows = max(1, math.ceil(n_classes / ncols))
        default_figsize = (3.0 * ncols, 3.2 * nrows)
    else:
        nrows = max(1, n_classes)
        ncols = spc
        default_figsize = (2.8 * ncols, 2.8 * nrows)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize or default_figsize,
        squeeze=False,
    )
    for ax in axes.flat:
        ax.axis("off")

    for row_idx, lbl in enumerate(unique_labels):
        cls_indices = split_idx[split_labels == lbl]
        if seed is not None:
            rng = np.random.default_rng(int(seed) + int(lbl))
            cls_indices = cls_indices[rng.permutation(len(cls_indices))]
        chosen = cls_indices[:spc]

        for col_idx, sample_idx in enumerate(chosen):
            ax = axes.flat[row_idx] if spc == 1 else axes[row_idx, col_idx]
            vis, w, h, mode = _decode_image_for_display(images[int(sample_idx)])
            ax.imshow(vis)
            if spc == 1 or col_idx == 0:
                ax.set_title(
                    f"{lbl}: {name_map[lbl]}\n({w}\u00d7{h}, {mode})",
                    fontsize=10,
                    pad=8,
                )
            else:
                ax.set_title(f"({w}\u00d7{h}, {mode})", fontsize=9, pad=6)

    fig.subplots_adjust(hspace=0.35, wspace=0.15)

    if save_path is not None:
        atomic_write_file(
            save_path,
            lambda tmp: fig.savefig(tmp, format="PNG", dpi=150, bbox_inches="tight"),
        )

    if show:
        if _is_notebook_environment():
            from IPython.display import display

            display(fig)
            plt.close(fig)
        else:
            plt.show()
            plt.close(fig)
        return None

    return fig


__all__ = ["preview"]
