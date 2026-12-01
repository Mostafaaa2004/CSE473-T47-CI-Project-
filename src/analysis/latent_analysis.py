"""Latent space analysis CLI & function contracts (implemented on feat/latent-analysis)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def plot_class_examples(*args: Any, **kwargs: Any) -> Path:
    """Plot preprocessed VAL example images for all 10 classes (Figure 1)."""
    raise NotImplementedError("Implemented on branch feat/latent-analysis.")


def plot_latent_projection(*args: Any, **kwargs: Any) -> Path:
    """Plot 2D t-SNE/UMAP projection of VAL latent representations colored by class."""
    raise NotImplementedError("Implemented on branch feat/latent-analysis.")


def plot_latent_traversals(*args: Any, **kwargs: Any) -> Path:
    """Traverse top active latent dimensions one at a time and decode image grids."""
    raise NotImplementedError("Implemented on branch feat/latent-analysis.")


def plot_latent_interpolations(*args: Any, **kwargs: Any) -> Path:
    """Interpolate linearly in latent space between cross-class VAL image pairs."""
    raise NotImplementedError("Implemented on branch feat/latent-analysis.")


def analyze_class_overlap(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Identify overlapping classes in latent space and save diagnostic examples."""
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


if __name__ == "__main__":
    main()
