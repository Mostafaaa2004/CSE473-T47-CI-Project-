"""Milestone 1 VAL-only latent-space analysis helpers and CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from madgan.core.io import atomic_write_file
from madgan.data.viz import _decode_image_for_display, _resolve_class_names
from madgan.engine.trainer import resolve_device

if TYPE_CHECKING:
    from madgan.data.datamodule import ImageNet10DataModule
    from madgan.models.base import BaseAutoencoder


def _validate_val_only(split: str) -> None:
    if split != "val":
        raise PermissionError(
            f"Exploratory latent analysis is restricted to split='val' (got split={split!r})."
        )


def _encode_val_split(
    model: BaseAutoencoder,
    data: ImageNet10DataModule,
    *,
    device: str | torch.device = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode every VAL image cleanly with ``extract_features`` without altering model mode."""
    dev = resolve_device(device)
    was_training = bool(model.training)
    latents_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    images_list: list[np.ndarray] = []

    try:
        model.to(dev)
        model.eval()
        loader = data.val_loader()
        with torch.no_grad():
            for batch in loader:
                if isinstance(batch, (tuple, list)) and len(batch) >= 2:
                    imgs, lbls = batch[0], batch[1]
                elif isinstance(batch, dict):
                    imgs = batch.get("image", batch.get("images"))
                    lbls = batch.get("label", batch.get("labels"))
                else:
                    raise TypeError(f"Unsupported batch type from val_loader(): {type(batch).__name__}")

                imgs_dev = imgs.to(dev)
                feats = model.extract_features(imgs_dev)
                latents_list.append(feats.detach().cpu().numpy().astype(np.float32, copy=False))
                labels_list.append(lbls.detach().cpu().numpy().astype(np.int64, copy=False))
                images_list.append(imgs.detach().cpu().numpy().astype(np.float32, copy=False))
    finally:
        model.train(was_training)

    if not latents_list:
        raise ValueError("Validation loader returned 0 batches; cannot run latent analysis.")

    return (
        np.concatenate(latents_list, axis=0),
        np.concatenate(labels_list, axis=0),
        np.concatenate(images_list, axis=0),
    )


def _decode_latents(
    model: BaseAutoencoder,
    z_np: np.ndarray,
    *,
    device: str | torch.device = "auto",
) -> np.ndarray:
    """Decode ``(B, D)`` latent vectors into ``(B, 3, H, W)`` float arrays in ``[0, 1]``."""
    dev = resolve_device(device)
    was_training = bool(model.training)
    try:
        model.to(dev)
        model.eval()
        z_t = torch.from_numpy(np.asarray(z_np, dtype=np.float32)).to(dev)
        with torch.no_grad():
            recon = model.decode(z_t)
            recon = torch.clamp(recon, 0.0, 1.0)
        return recon.detach().cpu().numpy().astype(np.float32, copy=False)
    finally:
        model.train(was_training)


def _save_figure(fig: Any, out_path: Path) -> Path:
    fmt = out_path.suffix.lstrip(".") or "png"
    atomic_write_file(
        out_path,
        lambda p: fig.savefig(p, format=fmt, dpi=150, bbox_inches="tight"),
    )
    return out_path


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
    seed: int = 47,
    max_samples: int | None = None,
    perplexity: float = 30.0,
) -> Path:
    """Plot 2D t-SNE/UMAP/PCA projection of VAL latent representations colored by class."""
    _validate_val_only(split)
    method_norm = str(method).strip().lower()
    if method_norm not in {"tsne", "pca", "umap"}:
        raise ValueError(
            f"Unsupported projection method={method!r}; expected one of 'tsne', 'pca', 'umap'."
        )

    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    latents, labels, _ = _encode_val_split(model, data, device=device)
    if max_samples is not None and 0 < int(max_samples) < len(latents):
        rng = np.random.default_rng(int(seed))
        keep_idx = np.sort(rng.choice(len(latents), size=int(max_samples), replace=False))
        latents = latents[keep_idx]
        labels = labels[keep_idx]

    n_samples, latent_dim = latents.shape
    if n_samples < 2:
        raise ValueError(f"Need at least 2 samples for 2D projection, got {n_samples}.")

    if latent_dim == 1:
        coords = np.column_stack([latents[:, 0], np.zeros(n_samples, dtype=np.float32)])
    elif method_norm == "pca":
        coords = PCA(n_components=2, random_state=int(seed)).fit_transform(latents)
    elif method_norm == "tsne":
        eff_perplexity = max(1.0, min(float(perplexity), max(1.0, (n_samples - 1) / 3.0)))
        if eff_perplexity >= n_samples:
            eff_perplexity = max(1.0, float(n_samples - 1) * 0.5)
        init_mode = "pca" if (latent_dim >= 2 and n_samples >= 4) else "random"
        coords = TSNE(
            n_components=2,
            perplexity=eff_perplexity,
            init=init_mode,
            learning_rate="auto",
            random_state=int(seed),
        ).fit_transform(latents)
    else:
        try:
            import umap
        except ImportError as exc:
            raise ImportError(
                "umap-learn is required for method='umap'. "
                "Install `umap-learn` or use method='tsne' / method='pca'."
            ) from exc
        eff_neighbors = max(2, min(15, n_samples - 1))
        coords = umap.UMAP(
            n_components=2,
            n_neighbors=eff_neighbors,
            random_state=int(seed),
        ).fit_transform(latents)

    unique_labels = sorted(int(c) for c in np.unique(labels))
    class_names = _resolve_class_names(None, unique_labels)
    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    try:
        for idx, cls_id in enumerate(unique_labels):
            mask = labels == cls_id
            color = cmap(cls_id % 10)
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=18,
                alpha=0.78,
                color=color,
                edgecolors="none",
                label=f"{cls_id}: {class_names.get(cls_id, f'class_{cls_id}')}",
            )

        ax.set_title(
            f"Latent Space {method_norm.upper()} ({split.upper()}, N={n_samples}, d={latent_dim})"
        )
        ax.set_xlabel(f"{method_norm.upper()} Dim 1")
        ax.set_ylabel(f"{method_norm.upper()} Dim 2")
        ax.grid(True, alpha=0.25, linestyle="--")
        ax.legend(loc="best", fontsize=8, markerscale=1.4, frameon=True)
        fig.tight_layout()

        out_path = Path(output_dir) / f"latent_projection_{method_norm}_{split}.png"
        return _save_figure(fig, out_path)
    finally:
        plt.close(fig)


def plot_latent_traversals(
    model: BaseAutoencoder,
    data: ImageNet10DataModule,
    output_dir: str | Path,
    *,
    top_k: int = 8,
    num_steps: int = 9,
    split: str = "val",
    device: str | torch.device = "auto",
    std_range: float = 2.5,
) -> Path:
    """Traverse top active latent dimensions one at a time and decode image grids."""
    _validate_val_only(split)
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")
    if int(num_steps) < 2:
        raise ValueError(f"num_steps must be >= 2, got {num_steps!r}")

    import matplotlib.pyplot as plt

    latents, _, _ = _encode_val_split(model, data, device=device)
    latent_dim = latents.shape[1]
    k = min(int(top_k), latent_dim)
    steps = int(num_steps)

    mean = latents.mean(axis=0)
    var = latents.var(axis=0)
    std = np.sqrt(np.maximum(var, 1e-8))

    # Anchor on the real VAL sample closest to the empirical centroid so non-traversed dims stay realistic.
    centroid_dists = np.linalg.norm(latents - mean[None, :], axis=1)
    z_anchor = latents[int(np.argmin(centroid_dists))].copy()
    top_dims = np.argsort(-var)[:k]
    offsets = np.linspace(-float(std_range), float(std_range), steps, dtype=np.float32)

    z_grid = np.repeat(z_anchor[None, :], k * steps, axis=0)
    for row_idx, dim in enumerate(top_dims):
        for col_idx, mult in enumerate(offsets):
            z_grid[row_idx * steps + col_idx, int(dim)] = mean[int(dim)] + mult * std[int(dim)]

    decoded = _decode_latents(model, z_grid, device=device)

    fig, axes = plt.subplots(k, steps, figsize=(1.55 * steps + 1.4, 1.55 * k + 0.8), squeeze=False)
    try:
        for row_idx, dim in enumerate(top_dims):
            for col_idx, mult in enumerate(offsets):
                ax = axes[row_idx, col_idx]
                vis, _, _, _ = _decode_image_for_display(decoded[row_idx * steps + col_idx])
                ax.imshow(vis)
                ax.set_xticks([])
                ax.set_yticks([])
                if row_idx == 0:
                    ax.set_title(f"{mult:+.1f}σ", fontsize=8)
                if col_idx == 0:
                    ax.set_ylabel(f"z[{int(dim)}]\nσ={std[int(dim)]:.2f}", fontsize=8, rotation=0, labelpad=28, va="center")

        fig.suptitle(
            f"Top-{k} Active Latent Dimension Traversals ({split.upper()}, ±{float(std_range):.1f}σ)",
            fontsize=11,
        )
        fig.tight_layout(rect=[0.04, 0.0, 1.0, 0.96])

        out_path = Path(output_dir) / f"latent_traversals_{split}.png"
        return _save_figure(fig, out_path)
    finally:
        plt.close(fig)


def plot_latent_interpolations(
    model: BaseAutoencoder,
    data: ImageNet10DataModule,
    output_dir: str | Path,
    *,
    num_pairs: int = 5,
    num_steps: int = 9,
    split: str = "val",
    device: str | torch.device = "auto",
    seed: int = 47,
) -> Path:
    """Interpolate linearly in latent space between cross-class VAL image pairs."""
    _validate_val_only(split)
    if int(num_pairs) < 1:
        raise ValueError(f"num_pairs must be >= 1, got {num_pairs!r}")
    if int(num_steps) < 2:
        raise ValueError(f"num_steps must be >= 2, got {num_steps!r}")

    import matplotlib.pyplot as plt

    latents, labels, _ = _encode_val_split(model, data, device=device)
    unique_labels = sorted(int(c) for c in np.unique(labels))
    class_names = _resolve_class_names(None, unique_labels)
    rng = np.random.default_rng(int(seed))

    pairs: list[tuple[int, int]] = []
    if len(unique_labels) >= 2:
        candidate_class_pairs: list[tuple[int, int]] = []
        for idx_a in range(len(unique_labels)):
            for idx_b in range(idx_a + 1, len(unique_labels)):
                candidate_class_pairs.append((unique_labels[idx_a], unique_labels[idx_b]))
        rng.shuffle(candidate_class_pairs)
        for p_idx in range(int(num_pairs)):
            c_a, c_b = candidate_class_pairs[p_idx % len(candidate_class_pairs)]
            idx_a = int(rng.choice(np.where(labels == c_a)[0]))
            idx_b = int(rng.choice(np.where(labels == c_b)[0]))
            pairs.append((idx_a, idx_b))
    else:
        n_total = len(latents)
        if n_total < 2:
            raise ValueError("Need at least 2 VAL samples to build latent interpolations.")
        for _ in range(int(num_pairs)):
            picked = rng.choice(n_total, size=2, replace=False)
            pairs.append((int(picked[0]), int(picked[1])))

    steps = int(num_steps)
    alphas = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    z_rows: list[np.ndarray] = []
    for idx_a, idx_b in pairs:
        z_a, z_b = latents[idx_a], latents[idx_b]
        for alpha in alphas:
            z_rows.append((1.0 - alpha) * z_a + alpha * z_b)
    decoded = _decode_latents(model, np.stack(z_rows, axis=0), device=device)

    n_rows = len(pairs)
    fig, axes = plt.subplots(n_rows, steps, figsize=(1.55 * steps + 1.6, 1.65 * n_rows + 0.8), squeeze=False)
    try:
        for row_idx, (idx_a, idx_b) in enumerate(pairs):
            lbl_a, lbl_b = int(labels[idx_a]), int(labels[idx_b])
            name_a = class_names.get(lbl_a, f"class_{lbl_a}")
            name_b = class_names.get(lbl_b, f"class_{lbl_b}")
            for col_idx, alpha in enumerate(alphas):
                ax = axes[row_idx, col_idx]
                vis, _, _, _ = _decode_image_for_display(decoded[row_idx * steps + col_idx])
                ax.imshow(vis)
                ax.set_xticks([])
                ax.set_yticks([])
                if row_idx == 0:
                    ax.set_title(f"α={alpha:.2f}", fontsize=8)
                if col_idx == 0:
                    ax.set_ylabel(f"{name_a}\n→ {name_b}", fontsize=8, rotation=0, labelpad=38, va="center")

        fig.suptitle(
            f"Cross-Class Linear Latent Interpolations ({split.upper()}, {n_rows} pairs)",
            fontsize=11,
        )
        fig.tight_layout(rect=[0.06, 0.0, 1.0, 0.96])

        out_path = Path(output_dir) / f"latent_interpolations_{split}.png"
        return _save_figure(fig, out_path)
    finally:
        plt.close(fig)


def analyze_class_overlap(
    model: BaseAutoencoder,
    data: ImageNet10DataModule,
    output_dir: str | Path,
    *,
    split: str = "val",
    device: str | torch.device = "auto",
    top_pairs: int = 3,
) -> dict[str, Any]:
    """Identify overlapping classes in latent space and save diagnostic matrices & examples."""
    _validate_val_only(split)
    import matplotlib.pyplot as plt

    latents, labels, images = _encode_val_split(model, data, device=device)
    unique_labels = sorted(int(c) for c in np.unique(labels))
    n_classes = len(unique_labels)
    if n_classes < 2:
        raise ValueError(f"Need at least 2 classes in split={split!r}, found {n_classes}.")

    class_names = _resolve_class_names(None, unique_labels)
    label_to_pos = {cls_id: pos for pos, cls_id in enumerate(unique_labels)}

    # Pairwise squared Euclidean distance matrix in latent space for LOO 1-NN and diagnostic pairs.
    z_f64 = latents.astype(np.float64, copy=False)
    sq_norms = np.sum(z_f64 * z_f64, axis=1, keepdims=True)
    dist_sq = np.maximum(0.0, sq_norms + sq_norms.T - 2.0 * (z_f64 @ z_f64.T))
    np.fill_diagonal(dist_sq, np.inf)

    nn_indices = np.argmin(dist_sq, axis=1)
    nn_dists = np.sqrt(np.maximum(0.0, dist_sq[np.arange(len(latents)), nn_indices]))
    nn_labels = labels[nn_indices]
    loo_acc = float(np.mean(nn_labels == labels))

    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    for true_lbl, pred_lbl in zip(labels.tolist(), nn_labels.tolist()):
        confusion[label_to_pos[int(true_lbl)], label_to_pos[int(pred_lbl)]] += 1

    centroids = np.stack([z_f64[labels == cls_id].mean(axis=0) for cls_id in unique_labels], axis=0)
    c_norms = np.sum(centroids * centroids, axis=1, keepdims=True)
    centroid_dists = np.sqrt(np.maximum(0.0, c_norms + c_norms.T - 2.0 * (centroids @ centroids.T)))

    pair_records: list[dict[str, Any]] = []
    for pos_a in range(n_classes):
        for pos_b in range(pos_a + 1, n_classes):
            cls_a, cls_b = unique_labels[pos_a], unique_labels[pos_b]
            cross_conf = int(confusion[pos_a, pos_b] + confusion[pos_b, pos_a])
            c_dist = float(centroid_dists[pos_a, pos_b])
            pair_records.append(
                {
                    "class_a": int(cls_a),
                    "class_b": int(cls_b),
                    "name_a": class_names.get(cls_a, f"class_{cls_a}"),
                    "name_b": class_names.get(cls_b, f"class_{cls_b}"),
                    "cross_confusions": cross_conf,
                    "a_to_b": int(confusion[pos_a, pos_b]),
                    "b_to_a": int(confusion[pos_b, pos_a]),
                    "centroid_distance": c_dist,
                }
            )

    pair_records.sort(key=lambda r: (-r["cross_confusions"], r["centroid_distance"]))
    short_names = [f"{c}: {class_names.get(c, str(c))}" for c in unique_labels]

    out_dir = Path(output_dir)

    # 1. Confusion & Centroid Distance Diagnostic Figure
    row_sums = np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    conf_rate = confusion.astype(np.float64) / row_sums

    fig_mat, (ax_conf, ax_dist) = plt.subplots(1, 2, figsize=(13.0, 5.5))
    try:
        im_c = ax_conf.imshow(conf_rate, cmap="Blues", vmin=0.0, vmax=1.0)
        ax_conf.set_title(f"LOO 1-NN Latent Confusion ({split.upper()}, acc={loo_acc:.1%})")
        ax_conf.set_xticks(range(n_classes))
        ax_conf.set_yticks(range(n_classes))
        ax_conf.set_xticklabels(short_names, rotation=40, ha="right", fontsize=8)
        ax_conf.set_yticklabels(short_names, fontsize=8)
        ax_conf.set_xlabel("Nearest Neighbor Class")
        ax_conf.set_ylabel("True Class")
        for i in range(n_classes):
            for j in range(n_classes):
                cnt = int(confusion[i, j])
                if cnt > 0:
                    txt_color = "white" if conf_rate[i, j] > 0.5 else "black"
                    ax_conf.text(j, i, str(cnt), ha="center", va="center", color=txt_color, fontsize=7)
        fig_mat.colorbar(im_c, ax=ax_conf, fraction=0.046, pad=0.04)

        im_d = ax_dist.imshow(centroid_dists, cmap="viridis")
        ax_dist.set_title("Pairwise Class Centroid L2 Distance")
        ax_dist.set_xticks(range(n_classes))
        ax_dist.set_yticks(range(n_classes))
        ax_dist.set_xticklabels(short_names, rotation=40, ha="right", fontsize=8)
        ax_dist.set_yticklabels(short_names, fontsize=8)
        fig_mat.colorbar(im_d, ax=ax_dist, fraction=0.046, pad=0.04)

        fig_mat.tight_layout()
        matrix_path = _save_figure(fig_mat, out_dir / f"class_overlap_matrix_{split}.png")
    finally:
        plt.close(fig_mat)

    # 2. Diagnostic Examples for Top Overlapping Pairs
    selected_pairs = pair_records[: max(1, min(int(top_pairs), len(pair_records)))]
    example_rows: list[tuple[dict[str, Any], int, int, float]] = []
    for rec in selected_pairs:
        cls_a, cls_b = rec["class_a"], rec["class_b"]
        mask_ab = ((labels == cls_a) & (nn_labels == cls_b)) | ((labels == cls_b) & (nn_labels == cls_a))
        cand_indices = np.where(mask_ab)[0]
        if len(cand_indices) > 0:
            best_q = int(cand_indices[int(np.argmin(nn_dists[cand_indices]))])
            best_nn = int(nn_indices[best_q])
            best_d = float(nn_dists[best_q])
        else:
            # Zero LOO errors between this pair -> show closest cross-class VAL pair in latent space.
            idx_a = np.where(labels == cls_a)[0]
            idx_b = np.where(labels == cls_b)[0]
            sub = dist_sq[np.ix_(idx_a, idx_b)]
            flat_pos = int(np.argmin(sub))
            ra, rb = divmod(flat_pos, len(idx_b))
            best_q = int(idx_a[ra])
            best_nn = int(idx_b[rb])
            best_d = float(np.sqrt(max(0.0, float(sub[ra, rb]))))
        example_rows.append((rec, best_q, best_nn, best_d))

    fig_ex, axes_ex = plt.subplots(
        len(example_rows), 2, figsize=(6.2, 2.5 * len(example_rows) + 0.7), squeeze=False
    )
    try:
        for row_idx, (rec, idx_q, idx_nn, pair_dist) in enumerate(example_rows):
            lbl_q = int(labels[idx_q])
            lbl_nn = int(labels[idx_nn])
            vis_q, _, _, _ = _decode_image_for_display(images[idx_q])
            vis_nn, _, _, _ = _decode_image_for_display(images[idx_nn])

            ax_left, ax_right = axes_ex[row_idx, 0], axes_ex[row_idx, 1]
            ax_left.imshow(vis_q)
            ax_left.set_title(f"Query: {class_names.get(lbl_q, lbl_q)} (#{idx_q})", fontsize=9)
            ax_left.set_xticks([])
            ax_left.set_yticks([])
            ax_left.set_ylabel(
                f"Rank {row_idx + 1}\nconf={rec['cross_confusions']}\nd_z={pair_dist:.2f}",
                fontsize=8,
                rotation=0,
                labelpad=36,
                va="center",
            )

            ax_right.imshow(vis_nn)
            ax_right.set_title(f"Nearest Neighbor: {class_names.get(lbl_nn, lbl_nn)} (#{idx_nn})", fontsize=9)
            ax_right.set_xticks([])
            ax_right.set_yticks([])

        fig_ex.suptitle(f"Closest Overlapping Class Pairs in Latent Space ({split.upper()})", fontsize=11)
        fig_ex.tight_layout(rect=[0.08, 0.0, 1.0, 0.95])
        examples_path = _save_figure(fig_ex, out_dir / f"class_overlap_examples_{split}.png")
    finally:
        plt.close(fig_ex)

    summary: dict[str, Any] = {
        "split": split,
        "num_samples": int(len(labels)),
        "num_classes": int(n_classes),
        "latent_dim": int(latents.shape[1]),
        "loo_1nn_accuracy": loo_acc,
        "class_names": {str(k): v for k, v in class_names.items()},
        "centroid_distances": [[float(v) for v in row] for row in centroid_dists],
        "confusion_matrix": [[int(v) for v in row] for row in confusion],
        "overlapping_pairs": pair_records,
        "matrix_figure_path": str(matrix_path),
        "examples_figure_path": str(examples_path),
    }
    summary_json_path = out_dir / f"class_overlap_summary_{split}.json"
    summary["summary_json_path"] = str(summary_json_path)
    atomic_write_file(
        summary_json_path,
        lambda p: p.write_text(json.dumps(summary, indent=2), encoding="utf-8"),
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Milestone 1 Latent Space Analysis.")
    parser.add_argument("--checkpoint", required=True, help="Trained AE/VAE checkpoint path.")
    parser.add_argument("--output-dir", default="results/figures", help="Directory for output figures.")
    parser.add_argument("--split", default="val", choices=["val"], help="Analysis split (VAL only).")
    parser.add_argument("--data", default=None, help="Path to ImageNet-10 .npz archive (defaults to base.yaml).")
    parser.add_argument(
        "--method",
        default="tsne",
        choices=["tsne", "pca", "umap"],
        help="2D projection method.",
    )
    parser.add_argument("--device", default="auto", help="Execution device ('auto', 'cpu', 'cuda', ...).")
    parser.add_argument("--top-k", type=int, default=8, help="Number of active latent dimensions to traverse.")
    parser.add_argument("--num-pairs", type=int, default=5, help="Number of cross-class interpolation pairs.")
    parser.add_argument("--num-steps", type=int, default=9, help="Steps per traversal / interpolation row.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    ns = parse_args(argv)
    _validate_val_only(ns.split)

    from madgan.core.config import load_base_config
    from madgan.data.datamodule import ImageNet10DataModule
    from madgan.models.base import BaseAutoencoder

    data_path = ns.data
    if data_path is None:
        base_cfg = load_base_config()
        data_path = base_cfg.get("paths", {}).get("data_npz")
    if not data_path:
        raise ValueError("Could not resolve dataset path; pass --data explicitly.")

    dm = ImageNet10DataModule(data_path)
    model = BaseAutoencoder.load_checkpoint(ns.checkpoint, map_location="cpu")

    out_dir = Path(ns.output_dir)
    ex_path = plot_class_examples(dm, out_dir, split=ns.split)
    proj_path = plot_latent_projection(
        model, dm, out_dir, method=ns.method, split=ns.split, device=ns.device
    )
    trav_path = plot_latent_traversals(
        model,
        dm,
        out_dir,
        top_k=ns.top_k,
        num_steps=ns.num_steps,
        split=ns.split,
        device=ns.device,
    )
    interp_path = plot_latent_interpolations(
        model,
        dm,
        out_dir,
        num_pairs=ns.num_pairs,
        num_steps=ns.num_steps,
        split=ns.split,
        device=ns.device,
    )
    overlap = analyze_class_overlap(model, dm, out_dir, split=ns.split, device=ns.device)

    print(
        f"[latent_analysis] split={ns.split} loo_1nn_acc={overlap['loo_1nn_accuracy']:.4f}\n"
        f"  examples:       {ex_path}\n"
        f"  projection:     {proj_path}\n"
        f"  traversals:     {trav_path}\n"
        f"  interpolations: {interp_path}\n"
        f"  overlap matrix: {overlap['matrix_figure_path']}\n"
        f"  overlap pairs:  {overlap['examples_figure_path']}\n"
        f"  overlap json:   {overlap['summary_json_path']}"
    )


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
