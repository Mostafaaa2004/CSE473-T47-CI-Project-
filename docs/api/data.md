# `madgan.data` & `madgan.data.preprocessing` — DataModules, Latent Scaling, Preview & Subset Builder

**Imports:**
- Package import: `from madgan.data import ...` and `from madgan.data.preprocessing import ...`
- Top-level re-exports on `import madgan as mg`: `ImageNet10DataModule`, `ImageNet10Dataset`, `LatentDataModule`, `LatentScaler`, `build_subset`, `clear_session_cache`, `ensure_local_npz`, `load_npz_dataset`, `make_dataloaders`, `preview`, `preview_reconstructions`, `verify_dataset`, `verify_splits`.

This layer manages single-file `.npz` storage, RAM-cached session loading across `%autoreload`, strict `TEST`-split access guards, deterministic TRAIN/VAL/TEST/10% DataLoaders, TRAIN-only latent feature standardization (`LatentScaler`), split-safe visualization (`preview`, `preview_reconstructions`), and raw ILSVRC-2012 subset preprocessing.

---

## Contents

- [DataModules & Datasets (`madgan.data`)](#datamodule--datasets)
- [Latent Standardization (`LatentScaler` & `LatentDataModule`)](#latent-standardization)
- [Caching, Augmentation & Loader Helpers](#caching-augmentation--loader-helpers)
- [Split-Safe Visualization (`preview` & `preview_reconstructions`)](#split-safe-visualization)
- [Subset Building & Verification (`madgan.data.preprocessing`)](#subset-building--verification)

---

## DataModules & Datasets

### `ImageNet10DataModule`

```python
class ImageNet10DataModule(SerializableMixin):
    def __init__(
        self,
        archive_path: str | Path | dict[str, np.ndarray],
        *,
        batch_size: int = 128,
        label_fraction: float = 1.0,
        augment_train: bool = False,
        seed: int = 47,
        num_workers: int = 2,
        local_cache_path: str | Path | None = None,
        cache: bool = True,
        augmentation_cfg: dict[str, Any] | None = None,
        synthetic_images: np.ndarray | None = None,
        synthetic_labels: np.ndarray | None = None,
        synthetic_ratio: float = 0.0,
        num_classes: int = 10,
    ) -> None
```

Split-safe PyTorch DataModule wrapping `imagenet10_64x64.npz` (or an in-memory array dictionary). Enforces `verify_splits(...)` on `.setup()`, caches loaded `.npz` arrays in process RAM across runs, guards `test_loader()` with `allow_test=True`, and supports Milestone 2 per-class synthetic sample mixing.

**Parameters**
- **archive_path** (`str | Path | dict[str, np.ndarray]`): Path to `.npz` dataset archive or an in-memory dict containing `"images"`, `"labels"`, `"train_idx"`, `"val_idx"`, `"test_idx"`, and `"train_10pct_idx"`.
- **batch_size** (`int`, default=`128`): Mini-batch size for TRAIN, VAL, and TEST loaders.
- **label_fraction** (`float`, default=`1.0`): Training regime; must be `1.0` (`train_idx`) or `0.1` (`train_10pct_idx`).
- **augment_train** (`bool`, default=`False`): Apply [`build_train_augmentation()`](#build_train_augmentation) to `train_loader()` batches only (`val_loader()` and `test_loader()` are never augmented).
- **seed** (`int`, default=`47`): Base seed for `torch.Generator` shuffling and `seed_worker`.
- **num_workers** (`int`, default=`2`): PyTorch `DataLoader` worker count (`0` for main-process loading).
- **local_cache_path** (`str | Path | None`, default=`None`): Optional fast local destination passed to `ensure_local_npz` before loading (e.g. `"/content/imagenet10_64x64.npz"`).
- **cache** (`bool`, default=`True`): Cache loaded `.npz` dictionary in `_SESSION_NPZ_CACHE` keyed by `(resolved_path, size, mtime_ns)`.
- **augmentation_cfg** (`dict[str, Any] | None`, default=`None`): Custom augmentation dictionary overriding `configs/base.yaml["augmentation"]`.
- **synthetic_images** (`np.ndarray | None`, default=`None`): Synthetic `uint8` images `(M, H, W, 3)` mixed into TRAIN when `synthetic_ratio > 0`.
- **synthetic_labels** (`np.ndarray | None`, default=`None`): Integer class labels `(M,)` paired with `synthetic_images`.
- **synthetic_ratio** (`float`, default=`0.0`): Number of synthetic samples added per real labelled image per class (e.g. `0.25`, `0.5`, `1.0` in Milestone 2).
- **num_classes** (`int`, default=`10`): Number of target classes.

**Attributes & Properties**
- **npz_data** (`dict[str, np.ndarray]`, *property*): Lazily calls `.setup()` and returns the verified split dictionary.

**Methods**
- `setup() -> ImageNet10DataModule`: Load `.npz` into RAM if needed and run `verify_splits(...)`. Returns `self`.
- `train_loader(seed: int | None = None) -> DataLoader`: Return seeded shuffled TRAIN loader (respecting `label_fraction` and `synthetic_ratio`).
- `val_loader() -> DataLoader`: Return clean, un-augmented, unshuffled VAL loader.
- `test_loader(*, allow_test: bool = False) -> DataLoader`: Return clean TEST loader. Raises `PermissionError` unless `allow_test=True`.
- `val_class_grid_batch(num_classes: int | None = None) -> torch.Tensor`: Return deterministic `[C, 3, H, W]` `float32` tensor containing one clean VAL image per class.
- `preview(*, split="train", samples_per_class=1, allow_test=False, seed=None, class_names=None, figsize=None, save_path=None, show=True) -> Any`: Delegates to [`preview()`](#preview).
- `describe(*, per_class: bool = False) -> DisplayTable`: Return a summary table of dataset paths, batch shape, and splits; when `per_class=True` and `.setup()` has run, attaches a `Per-Class Split Counts` subtable (`Label`, `Class`, `Train`, `Val`, `Test`, `Train 10%`, `Total` + highlighted `TOTAL`). Calling without `.setup()` never triggers disk I/O.
- `_repr_html_() -> str`: Render `self.describe()._repr_html_()` in notebooks.
- `get_config() -> dict[str, Any]`: Return JSON-serializable config (raises `TypeError` if constructed from an in-memory dict).

**Raises**
- `ValueError`: Invalid `label_fraction` (not `1.0` or `0.1`), negative `synthetic_ratio`, or insufficient synthetic samples per class.
- `PermissionError`: Calling `test_loader()` without `allow_test=True`.

**Examples**
```python
import madgan as mg

data = mg.ImageNet10DataModule(
    "data/imagenet10_64x64.npz",
    batch_size=128,
    augment_train=False,
    seed=47,
).setup()

data.describe(per_class=True)
data.preview(split="train")
xb, yb = next(iter(data.val_loader()))  # (128, 3, 64, 64), float32 in [0, 1]
```

---

### `ImageNet10Dataset`

```python
class ImageNet10Dataset(torch.utils.data.Dataset):
    def __init__(self, images, labels, indices, transform=None) -> None
```

Lightweight PyTorch `Dataset` indexing `images[indices[pos]]` and `labels[indices[pos]]`. When `transform=None`, applies `uint8_hwc_to_float_chw` and returns `(float32_chw_tensor, int_label)`.

---

## Latent Standardization

### `LatentScaler`

```python
class LatentScaler:
    def __init__(self, eps: float = 1e-6) -> None
```

Scikit-learn-style feature standardizer fitting per-dimension mean and standard deviation strictly on `TRAIN` latent vectors:

$$z_{\text{std}} = \frac{z - \mu_{\text{train}}}{\sigma_{\text{train}} + \epsilon}$$

**Parameters**
- **eps** (`float`, default=`1e-6`): Numerical stability floor added to feature standard deviations.

**Attributes & Properties**
- **mean_** (`np.ndarray | None`): Fitted per-dimension mean `(latent_dim,)` (`float32`).
- **std_** (`np.ndarray | None`): Fitted per-dimension scale `std + eps` `(latent_dim,)` (`float32`).
- **is_fitted** (`bool`, *property*): `True` once `.fit()` has succeeded.

**Methods**
- `fit(z_train: np.ndarray) -> LatentScaler`: Fit `mean_` and `std_` from 2D non-empty `z_train`. Returns `self`.
- `transform(z: np.ndarray) -> np.ndarray`: Standardize `z` using fitted statistics. Raises `RuntimeError` if unfitted.
- `fit_transform(z_train: np.ndarray) -> np.ndarray`: Fit on `z_train` and return transformed array.
- `state_dict() -> dict[str, Any]`: Export JSON-serializable `{"mean": [...], "std": [...], "eps": ...}`.
- `from_state_dict(state: dict[str, Any]) -> LatentScaler` *(classmethod)*: Restore a fitted scaler.

**See Also:** [`StandardizedProbe`](models.md#standardizedprobe) embeds fitted `mean_` and `std_` directly inside `nn.Module` buffers for portable probe checkpoints.

---

### `LatentDataModule`

```python
class LatentDataModule:
    def __init__(
        self,
        source: str | Path | dict[str, np.ndarray],
        *,
        batch_size: int = 256,
        label_fraction: float = 1.0,
        seed: int = 47,
        standardize: bool = True,
        eval_batch_size: int = 512,
    ) -> None
```

Split-safe DataModule serving cached frozen latent representations (`z_train`, `y_train`, `z_train_10pct`, `y_train_10pct`, `z_val`, `y_val`, `z_test`, `y_test`) typically produced by [`extract_and_cache_latents`](experiments.md#extract_and_cache_latents). When `standardize=True`, `LatentScaler` is fitted strictly on `z_train` (or `z_train_10pct` when `label_fraction=0.1`).

**Attributes & Properties**
- **scaler** (`LatentScaler`): Underlying TRAIN-fitted scaler instance.
- **latent_dim** (`int`, *property*): Latent feature dimensionality inferred on `.setup()`.

**Methods**
- `setup() -> LatentDataModule`: Load archive/dict and fit `self.scaler` if `standardize=True`.
- `train_loader(seed: int | None = None) -> DataLoader`
- `val_loader() -> DataLoader`
- `test_loader(*, allow_test: bool = False) -> DataLoader` *(raises `PermissionError` unless `allow_test=True`)*

---

## Caching, Augmentation & Loader Helpers

| Function | Signature | Description |
|---|---|---|
| `ensure_local_npz` | `(source_path: str | Path, local_path: str | Path = "/content/imagenet10_64x64.npz") -> Path` | Copies `.npz` once from slow storage (Drive) to fast local SSD atomically if sizes differ and `dst.parent` exists; returns `source_path` otherwise. |
| `load_npz_dataset` | `(npz_path: str | Path, *, cache: bool = True) -> dict[str, np.ndarray]` | Loads dataset arrays into RAM; caches by `(path, st_size, st_mtime_ns)` in `_SESSION_NPZ_CACHE` so `%autoreload` never reloads from disk. |
| `clear_session_cache` | `() -> None` | Clears `_SESSION_NPZ_CACHE`. |
| `make_dataloaders` | `(npz_data, batch_size=128, label_mode="100pct", augment_train=False, seed=47, num_workers=2, aug_cfg=None) -> dict[str, DataLoader]` | Legacy/low-level dict builder returning `{"train": ..., "val": ..., "test": ...}` for `"100pct"` or `"10pct"`. |
| `build_train_augmentation` | `(aug_cfg: dict[str, Any] | None = None)` | Builds shared torchvision `Compose` (`ToPILImage -> RandomCrop(64, padding=4, padding_mode='reflect') -> RandomHorizontalFlip(0.5) -> ColorJitter(0.15, 0.15, 0.15) -> ToTensor`). |
| `get_one_val_index_per_class` | `(npz_data: dict[str, np.ndarray], num_classes: int = 10) -> np.ndarray` | Deterministic fixed VAL index array containing the first VAL sample for each class `0..num_classes-1`. |
| `uint8_hwc_to_float_chw` | `(img_hwc: np.ndarray) -> np.ndarray` | Converts `(H, W, 3) uint8` `[0..255]` to contiguous `(3, H, W) float32` `[0, 1]`. |
| `seed_worker` | `(worker_id: int) -> None` | Deterministically seeds Python `random` and `numpy.random` in DataLoader worker processes. |

---

## Split-Safe Visualization

### `preview`

```python
preview(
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
) -> Any
```

Render a per-class sample grid from a single split (`"train"`, `"train_10pct"`, `"val"`, or `"test"`). Supports both `uint8` HWC arrays and compressed `bytes` payloads.

**Parameters**
- **data** (`ImageNet10DataModule | Mapping | str | Path`): Loaded DataModule, NPZ dict, or `.npz` path.
- **split** (`str`, default=`"train"`): Split to inspect; never leaks samples across splits.
- **samples_per_class** (`int`, default=`1`): Number of images per class (`1` renders a 2x5 grid; `>1` renders `num_classes x samples_per_class`).
- **allow_test** (`bool`, default=`False`): Required to inspect `split="test"`.
- **seed** (`int | None`, default=`None`): Random sampling seed per class when not `None`.
- **class_names** (`Mapping[int, str] | Sequence[str] | None`, default=`None`): Optional label names overriding `get_synset_maps()`.
- **figsize** (`tuple[float, float] | None`, default=`None`): Custom Matplotlib figure size.
- **save_path** (`str | Path | None`, default=`None`): Atomically write PNG output when provided.
- **show** (`bool`, default=`True`): Display inline and return `None`, or return Matplotlib `Figure` when `show=False`.

**Raises**
- `ValueError`: If `split` is invalid or `samples_per_class < 1`.
- `PermissionError`: If `split == "test"` without `allow_test=True`.

---

### `preview_reconstructions`

```python
preview_reconstructions(
    model: Any,
    data: Any,
    *,
    split: str = "val",
    allow_test: bool = False,
    seed: int | None = None,
    class_names: Mapping[int, str] | Sequence[str] | None = None,
    device: str | Any = "auto",
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> Any
```

Encode and decode one image per class from `split`, compute grid MSE, and display a 2-row comparison (`Original` over `Reconstructed`), preserving `model.training` mode on exit. Also exposed as [`BaseAutoencoder.preview_reconstructions()`](models.md#baseautoencoder).

---

## Subset Building & Verification

`from madgan.data.preprocessing import ...`

### CLI Entrypoint

```bash
python -m madgan.data.preprocessing --smoke-test
python -m madgan.data.preprocessing --input-root /path/to/imagenet --output-dir data
```

Provided via `src/madgan/data/preprocessing/__main__.py` (invoking cleanly with zero `runpy` `RuntimeWarning`).

### Preprocessing Constants & Functions

| Symbol | Signature / Value | Description |
|---|---|---|
| `BICUBIC` | `PIL.Image.Resampling.BICUBIC` | Deterministic bicubic resampling filter. |
| `RESIZE_METHOD` | `"resize_shorter_side_to_64_then_center_crop_64x64"` | Documented spatial normalization method. |
| `VALID_EXTS` | `{".png", ".jpeg", ".jpg"}` | Accepted source image extensions. |
| `build_subset` | `(input_root, output_dir=None, val_gt_path=None, max_train_per_class=None, base_cfg=None) -> tuple[Path, dict[str, Any]]` | Converts raw ILSVRC-2012 train/val folders into `<200 MB` `imagenet10_64x64.npz`, `*.npy` indices, `splits.json`, `dataset_meta.json`, and `checksums.json`. |
| `run_smoke_test` | `() -> None` | Generates synthetic L/RGB/CMYK ImageNet files in a temp directory, runs `build_subset`, and validates output shapes, stats, and splits. |
| `verify_dataset` | `(data_dir=None, npz_path=None, verify_checksum=True, check_companion_files=True, verbose=True, base_cfg=None) -> tuple[dict, dict]` | Verifies SHA-256 checksums, array schemas, companion files, `verify_splits`, and metadata consistency. |
| `verify_splits` | `(train_idx, val_idx, test_idx, train_10pct_idx) -> None` | Raises `AssertionError` / `ValueError` if any split is non-disjoint, duplicated, or `train_10pct_idx` is not a subset of `train_idx`. |
| `preprocess_image` | `(img_path, target_size=64, channels=3, return_mode=False)` | Converts L/CMYK/RGBA images to RGB, resizes shorter side to `target_size` (Bicubic), center-crops, and returns `uint8 (64, 64, 3)`. |
| `compute_train_channel_stats` | `(images, train_idx) -> tuple[list[float], list[float]]` | Computes per-channel RGB mean and std `[0, 1]` strictly over `train_idx`. |
| `make_stratified_train_val_split` | `(labels, val_fraction=0.1, seed=47, num_classes=10) -> tuple[np.ndarray, np.ndarray]` | Stratified TRAIN / VAL split (`seed=47`). |
| `make_stratified_subset` | `(candidate_indices, all_labels, fraction=0.1, seed=47, num_classes=10) -> np.ndarray` | Stratified `train_10pct_idx` subset drawn from `train_idx`. |
| `discover_imagenet_paths` | `(input_root, classes=None) -> tuple[Path, Path, Path]` | Discovers raw ILSVRC-2012 `train/`, `val/`, and `LOC_val_solution.csv` / ground-truth file. |
| `collect_train_entries` | `(train_dir, excluded_filenames=None, max_per_class=None, classes=None) -> tuple[list[tuple[Path, int, str]], int]` | Collects deterministic sorted training image paths per synset. |
| `collect_test_entries` | `(val_dir, val_gt_map, excluded_filenames=None) -> tuple[list[tuple[Path, int, str]], int]` | Collects official ILSVRC-2012 validation images belonging to the 10 team classes. |
| `load_val_ground_truth` | `(val_gt_path, val_dir, synset_to_label=None) -> dict[str, int]` | Parses Kaggle/ILSVRC validation ground-truth labels. |
