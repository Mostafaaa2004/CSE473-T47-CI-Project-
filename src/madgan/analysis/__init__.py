"""Latent-space visualization and diagnostic analysis contracts."""

from __future__ import annotations

from madgan.analysis.latent_analysis import (
    analyze_class_overlap,
    plot_class_examples,
    plot_latent_interpolations,
    plot_latent_projection,
    plot_latent_traversals,
)

__all__ = [
    "analyze_class_overlap",
    "plot_class_examples",
    "plot_latent_interpolations",
    "plot_latent_projection",
    "plot_latent_traversals",
]
