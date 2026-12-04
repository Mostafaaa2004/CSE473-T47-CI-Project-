"""Milestone 1 VAL-only latent-space analysis contracts (implemented on feat/latent-analysis)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

    from madgan.data.datamodule import ImageNet10DataModule
    from madgan.models.base import BaseAutoencoder


def _validate_val_only(split: str) -> None:
    if split != "val":
        raise PermissionError(
            f"Exploratory latent analysis is restricted to split='val' (got split={split!r})."
        )


def plot_class_examples(
    data: ImageNet10DataModule,
    output_dir: str | Path,
    *,
    split: str = "val",
    samples_per_class: int = 1,
) -> Path:
    """Plot preprocessed VAL example images for all 10 classes (Figure 1)."""
    _validate_val_only(split)
    import matplotlib.pyplot as plt

    from madgan.data.viz import preview

    out_path = Path(output_dir) / f"class_examples_{split}.png"
    fig = preview(
        data,
        split=split,
        samples_per_class=samples_per_class,
        save_path=out_path,
        show=False,
    )
    if fig is not None:
        plt.close(fig)
    return out_path


def plot_latent_projection(
    model: BaseAutoencoder,
    data: ImageNet10DataModule,
    output_dir: str | Path,
    *,
    method: str = "tsne",
    split: str = "val",
    device: str | torch.device = "auto",
) -> Path:
    """Plot 2D t-SNE/UMAP projection of VAL latent representations colored by class."""
    del model, data, output_dir, method, device
    _validate_val_only(split)
    raise NotImplementedError("Implemented on branch feat/latent-analysis.")


def plot_latent_traversals(
    model: BaseAutoencoder,
    data: ImageNet10DataModule,
    output_dir: str | Path,
    *,
    top_k: int = 8,
    num_steps: int = 9,
    split: str = "val",
    device: str | torch.device = "auto",
) -> Path:
    """Traverse top active latent dimensions one at a time and decode image grids."""
    del model, data, output_dir, top_k, num_steps, device
    _validate_val_only(split)
    raise NotImplementedError("Implemented on branch feat/latent-analysis.")


def plot_latent_interpolations(
    model: BaseAutoencoder,
    data: ImageNet10DataModule,
    output_dir: str | Path,
    *,
    num_pairs: int = 5,
    num_steps: int = 9,
    split: str = "val",
    device: str | torch.device = "auto",
) -> Path:
    """Interpolate linearly in latent space between cross-class VAL image pairs."""
    del model, data, output_dir, num_pairs, num_steps, device
    _validate_val_only(split)
    raise NotImplementedError("Implemented on branch feat/latent-analysis.")


def analyze_class_overlap(
    model: BaseAutoencoder,
    data: ImageNet10DataModule,
    output_dir: str | Path,
    *,
    split: str = "val",
    device: str | torch.device = "auto",
) -> dict[str, Any]:
    """Identify overlapping classes in latent space and save diagnostic examples."""
    del model, data, output_dir, device
    _validate_val_only(split)
    raise NotImplementedError("Implemented on branch feat/latent-analysis.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Milestone 1 Latent Space Analysis.")
    parser.add_argument("--checkpoint", required=True, help="Trained AE/VAE checkpoint path.")
    parser.add_argument("--output-dir", default="results/figures", help="Directory for output figures.")
    parser.add_argument("--split", default="val", choices=["val"], help="Analysis split (VAL only).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    _ = parse_args(argv)
    raise NotImplementedError("Latent space analysis CLI will be implemented on branch feat/latent-analysis.")


__all__ = [
    "analyze_class_overlap",
    "main",
    "parse_args",
    "plot_class_examples",
    "plot_latent_interpolations",
    "plot_latent_projection",
    "plot_latent_traversals",
]


if __name__ == "__main__":
    main()
