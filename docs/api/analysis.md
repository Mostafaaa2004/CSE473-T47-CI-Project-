# `madgan.analysis` — VAL-Only Latent Space Analysis

**Imports:**
- Package import: `from madgan.analysis import ...`
- Top-level re-exports on `import madgan as mg`: `analyze_class_overlap`, `plot_class_examples`, `plot_latent_interpolations`, `plot_latent_projection`, `plot_latent_traversals`.

`madgan.analysis` provides Milestone 1 Part 2 exploratory latent-space visualizations and diagnostics (class projections, active-dimension traversals, cross-class interpolations, and nearest-neighbor class-overlap diagnostics) shared seamlessly across `ConvAE` and `ConvVAE`.

---

## Strict Protocol Guard (`split="val"`)

Every function in `madgan.analysis` calls `_validate_val_only(split)` and **raises `PermissionError`** if `split != "val"` so exploratory visualizations can never inspect or leak `TEST` samples.

## Implementation Status

| Function | Status | Output Artifacts |
|---|---|---|
| [`plot_class_examples`](#plot_class_examples) | **Implemented** | `class_examples_val.png` |
| [`plot_latent_projection`](#plot_latent_projection) | **Implemented** | `latent_projection_<method>_val.png` (`tsne`, `pca`, or `umap`) |
| [`plot_latent_traversals`](#plot_latent_traversals) | **Implemented** | `latent_traversals_val.png` |
| [`plot_latent_interpolations`](#plot_latent_interpolations) | **Implemented** | `latent_interpolations_val.png` |
| [`analyze_class_overlap`](#analyze_class_overlap) | **Implemented** | `class_overlap_matrix_val.png`, `class_overlap_examples_val.png`, `class_overlap_summary_val.json` |
| `madgan.analysis.latent_analysis` CLI | **Implemented** | Runs the full analysis suite from `--checkpoint` and `--data` (or `base.yaml`). |

---

## API Reference

### `plot_class_examples`

```python
plot_class_examples(
    data: ImageNet10DataModule,
    output_dir: str | Path,
    *,
    split: str = "val",
    samples_per_class: int = 1,
) -> Path
```

Plot and save preprocessed class example images (`class_examples_val.png`) inside `output_dir`.

**Parameters**
- **data** (`ImageNet10DataModule`): Setup dataset module.
- **output_dir** (`str | Path`): Destination directory for `class_examples_<split>.png`.
- **split** (`str`, default=`"val"`): Must be `"val"`.
- **samples_per_class** (`int`, default=`1`): Number of images sampled per class.

**Returns:** `pathlib.Path` to saved PNG.  
**Raises:** `PermissionError` if `split != "val"`.

---

### `plot_latent_projection`

```python
plot_latent_projection(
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
) -> Path
```

Encode `VAL` images via `model.extract_features(x)` (`z` for `ConvAE`, posterior mean `mu` for `ConvVAE`) and render a 2D scatter plot colored by class label.

**Parameters**
- **method** (`str`, default=`"tsne"`): Projection backend (`"tsne"`, `"pca"`, or `"umap"` — `"umap"` requires optional `umap-learn`).
- **split** (`str`, default=`"val"`): Must be `"val"`.
- **device** (`str | torch.device`, default=`"auto"`): Execution device (`"auto"`, `"cpu"`, `"cuda"`).
- **seed** (`int`, default=`47`): Random seed for dimensionality reduction and optional subsampling.
- **max_samples** (`int | None`, default=`None`): Optional subsample cap before projecting.
- **perplexity** (`float`, default=`30.0`): Target t-SNE perplexity (automatically clamped below `n_samples` on small splits).

**Returns:** `pathlib.Path` to `latent_projection_<method>_val.png`.  
**Raises:** `PermissionError` if `split != "val"`, `ValueError` for unknown `method` or `< 2` samples, `ImportError` if `method="umap"` without `umap-learn`.

---

### `plot_latent_traversals`

```python
plot_latent_traversals(
    model: BaseAutoencoder,
    data: ImageNet10DataModule,
    output_dir: str | Path,
    *,
    top_k: int = 8,
    num_steps: int = 9,
    split: str = "val",
    device: str | torch.device = "auto",
    std_range: float = 2.5,
) -> Path
```

Rank latent dimensions by descending empirical variance across `VAL`, anchor non-traversed coordinates at the `VAL` sample closest to the latent centroid, sweep the top `top_k` dimensions over `mean[d] ± std_range * std[d]` in `num_steps` steps, and decode via `model.decode(z)`.

**Returns:** `pathlib.Path` to `latent_traversals_val.png`.  
**Raises:** `PermissionError` if `split != "val"`.

---

### `plot_latent_interpolations`

```python
plot_latent_interpolations(
    model: BaseAutoencoder,
    data: ImageNet10DataModule,
    output_dir: str | Path,
    *,
    num_pairs: int = 5,
    num_steps: int = 9,
    split: str = "val",
    device: str | torch.device = "auto",
    seed: int = 47,
) -> Path
```

Sample `num_pairs` distinct cross-class `VAL` image pairs, linearly interpolate $(1 - \alpha) z_A + \alpha z_B$ for $\alpha \in [0, 1]$ over `num_steps` steps, and decode via `model.decode(z)`.

**Returns:** `pathlib.Path` to `latent_interpolations_val.png`.  
**Raises:** `PermissionError` if `split != "val"`.

---

### `analyze_class_overlap`

```python
analyze_class_overlap(
    model: BaseAutoencoder,
    data: ImageNet10DataModule,
    output_dir: str | Path,
    *,
    split: str = "val",
    device: str | torch.device = "auto",
    top_pairs: int = 3,
) -> dict[str, Any]
```

Compute pairwise class centroid L2 distances and leave-one-out 1-NN classification in latent space on `VAL`. Atomically saves `class_overlap_matrix_val.png`, `class_overlap_examples_val.png` (side-by-side closest cross-class neighbor pairs for the top `top_pairs` overlapping classes), and `class_overlap_summary_val.json`.

**Returns:** `dict[str, Any]` containing `split`, `num_samples`, `num_classes`, `latent_dim`, `loo_1nn_accuracy`, `class_names`, `centroid_distances`, `confusion_matrix`, `overlapping_pairs`, `matrix_figure_path`, `examples_figure_path`, and `summary_json_path`.  
**Raises:** `PermissionError` if `split != "val"`.

---

## CLI Usage

```bash
python -m madgan.analysis.latent_analysis \
    --checkpoint results/artifacts/m1_vae_d128_b1_wu/best.pt \
    --data data/imagenet10_64x64.npz \
    --output-dir results/figures/vae_analysis \
    --method tsne \
    --top-k 8 \
    --num-pairs 5 \
    --num-steps 9 \
    --split val
```

`parse_args(argv=None)` supports `--checkpoint` (required), `--output-dir`, `--split` (`val` only), `--data`, `--method` (`tsne` | `pca` | `umap`), `--device`, `--top-k`, `--num-pairs`, and `--num-steps`.

---

## Notebook Workflow Using a Frozen AE or VAE Winner

```python
import json
import madgan as mg

paths = mg.get_paths(DRIVE_ROOT)
data = mg.ImageNet10DataModule(
    mg.ensure_local_npz(paths["npz_path"]),
    batch_size=128,
    seed=47,
).setup()

# Reload and freeze any Part 1 winner (ConvAE or ConvVAE)
summary_path = paths["results_dir"] / "artifacts" / "m1_vae_sweep" / "m1_vae_sweep_summary.json"
summary = json.loads(summary_path.read_text())
winner_ckpt = paths["results_dir"] / summary["winner"]["best_checkpoint_rel_path"]

model = mg.MadGanModule.load_checkpoint(winner_ckpt, map_location="auto").eval()
for p in model.parameters():
    p.requires_grad = False

out_dir = paths["figures_dir"] / summary["winner"]["run_id"]
mg.plot_class_examples(data, out_dir, split="val")
mg.plot_latent_projection(model, data, out_dir, method="tsne", split="val")
mg.plot_latent_traversals(model, data, out_dir, top_k=8, num_steps=9, split="val")
mg.plot_latent_interpolations(model, data, out_dir, num_pairs=5, num_steps=9, split="val")
overlap = mg.analyze_class_overlap(model, data, out_dir, split="val")
print("VAL LOO 1-NN accuracy:", overlap["loo_1nn_accuracy"])
```
