# `madgan.core` — Configs, Types, Registries, Serialization & Display

**Imports:**
- Package import: `from madgan.core import ...`
- Top-level re-exports: all `madgan.core.__all__` symbols (plus `RichText` in `madgan.core.display`) are available on `import madgan as mg` except `DEFAULT_BASE_CONFIG_PATH` and `load_packaged_defaults` (import those from `madgan.core` / `madgan.core.config` if needed).

`madgan.core` provides configuration resolution with collision-safe overrides, typed containers (`LatentOutput`, `StepOutput`, `TrainState`, `RunResult`), decorator registries, Keras/scikit-learn object serialization (`SerializableMixin`, `clone`), rich notebook tables (`DisplayTable`, `RichText`), multi-backend RNG state capture, and atomic file I/O.

---

## Contents

- [Configuration & Paths](#configuration--paths)
- [Typed State & Output Containers](#typed-state--output-containers)
- [Open Registries](#open-registries)
- [Serialization & Cloning](#serialization--cloning)
- [Notebook & Terminal Display](#notebook--terminal-display)
- [Reproducibility & Atomic I/O](#reproducibility--atomic-io)

---

## Configuration & Paths

### Module Constants

| Constant | Type | Description |
|---|---|---|
| `PROJECT_ROOT` | `pathlib.Path` | Repository root directory resolved relative to `madgan/core/config.py`. |
| `DEFAULT_BASE_CONFIG_PATH` | `pathlib.Path` | `PROJECT_ROOT / "configs" / "base.yaml"`. |

---

### `load_base_config`

```python
load_base_config(path: str | Path | None = None) -> dict[str, Any]
```

Load and validate the shared project baseline configuration (`dataset`, `splits`, `augmentation`, `protocol`, `paths`).

**Parameters**
- **path** (`str | Path | None`, default=`None`): Explicit path to a base YAML file.

**Resolution Precedence**
1. Explicit `path` argument
2. `MADGAN_BASE_CONFIG` environment variable
3. `./configs/base.yaml` in the current working directory
4. `DEFAULT_BASE_CONFIG_PATH` (`<repo>/configs/base.yaml`)
5. Bundled [`load_packaged_defaults()`](#load_packaged_defaults) (`madgan/core/defaults.yaml`)

**Raises**
- `FileNotFoundError`: If an explicit/env YAML path does not exist.
- `ValueError`: If any required section (`dataset`, `splits`, `augmentation`, `protocol`, `paths`) is missing.

---

### `load_packaged_defaults`

```python
load_packaged_defaults() -> dict[str, Any]
```

Load the packaged `madgan/core/defaults.yaml` baseline via `importlib.resources` (used automatically when `madgan` is installed outside the source tree without a local `configs/base.yaml`).

---

### `load_config`

```python
load_config(
    yaml_path: str | Path,
    overrides: dict[str, Any] | None = None,
    validate: bool = True,
    base_config: str | Path | None = None,
) -> dict[str, Any]
```

Load an experiment YAML, deep-merge it onto the base configuration, apply dotted/nested overrides, and optionally validate protocol invariants.

**Parameters**
- **yaml_path** (`str | Path`): Experiment config YAML path.
- **overrides** (`dict[str, Any] | None`, default=`None`): Dotted or nested override mapping applied via `apply_overrides`.
- **validate** (`bool`, default=`True`): Validate required fields and trial caps when `"trials"` or `"task"` is present.
- **base_config** (`str | Path | None`, default=`None`): Optional base YAML path overriding `base_config` in the experiment YAML or `load_base_config()`.

**Returns**
- `dict[str, Any]`: Merged configuration dict containing `"_config_path"` (resolved path string).

**Examples**
```python
import madgan as mg

cfg = mg.load_config(
    "configs/m1_ae_d128.yaml",
    overrides={"model.latent_dim": 64, "train.epochs": 10},
)
```

---

### `deep_merge`

```python
deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]
```

Recursively merge `override` into a `copy.deepcopy` of `base` without mutating either input. Nested `dict` values are merged recursively; non-dict values replace the base entry.

---

### `normalize_overrides`

```python
normalize_overrides(overrides: dict[str, Any] | None) -> dict[str, Any]
```

Expand dotted keys such as `{"model.latent_dim": 64}` into nested dictionaries (`{"model": {"latent_dim": 64}}`) while preserving existing nested keys.

**Raises**
- `ValueError`: If a dotted key contains empty segments (e.g. `"model..dim"`) or conflicts between a dict and a scalar leaf.

---

### `apply_overrides`

```python
apply_overrides(cfg: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]
```

Return a deep copy of `cfg` merged with normalized `overrides`, accumulating the normalized delta inside `cfg["_applied_overrides"]` for collision guarding.

---

### `parse_cli_overrides`

```python
parse_cli_overrides(items: list[str] | None) -> dict[str, Any]
```

Parse repeatable CLI `-o key=value` flags using `yaml.safe_load` for typed values (`int`, `float`, `bool`, lists, dicts, `null`), then normalize dotted paths.

**Examples**
```python
ov = mg.parse_cli_overrides(["model.latent_dim=64", "train.augment_train=false"])
# {"model": {"latent_dim": 64}, "train": {"augment_train": False}}
```

---

### `resolve_run_id_with_overrides`

```python
resolve_run_id_with_overrides(
    cfg: dict[str, Any],
    extra_overrides: dict[str, Any] | None = None,
) -> tuple[str, bool]
```

Protect canonical benchmark runs from being overwritten when ad-hoc overrides are supplied without an explicit `run_id`.

**Returns**
- `(resolved_run_id, was_guarded)`: If overrides were applied and `"run_id"` was not explicitly overridden, returns `(f"{base_run_id}__ov_{sha256[:8]}", True)` and emits a `UserWarning`; otherwise returns `(base_run_id, False)`.

---

### `validate_config`

```python
validate_config(cfg: dict[str, Any], source_path: Path | None = None) -> None
```

Validate that `cfg` defines `run_id`, `task`, `model.type`, non-empty unique `trial_id` entries if `"trials"` is present, and `len(trials) <= protocol.max_trials_per_model` (default `8`).

**Raises**
- `ValueError`: On any missing field, duplicate `trial_id`, or exceeded trial cap.

---

### `get_classes`

```python
get_classes(base_cfg: dict[str, Any] | None = None) -> list[tuple[int, str, str]]
```

Return the 10 assignment classes as `[(label, synset, name), ...]`, e.g. `[(0, "n01860187", "black swan"), ...]`.

---

### `get_synset_maps`

```python
get_synset_maps(
    base_cfg: dict[str, Any] | None = None,
) -> tuple[dict[str, int], dict[int, str], dict[int, str]]
```

Return `(SYNSET_TO_LABEL, LABEL_TO_SYNSET, LABEL_TO_NAME)` derived from `dataset.classes`.

---

### `get_paths`

```python
get_paths(project_root: str | Path | None = None) -> dict[str, Path]
```

Resolve canonical project paths for local, Kaggle, or Google Drive execution. Precedence: `project_root` argument > `CI_PROJECT_ROOT` environment variable > `PROJECT_ROOT`.

**Returned Dictionary Keys**

| Key | Relative Location | Purpose |
|---|---|---|
| `root` | `.` | Project/Drive root directory |
| `configs_dir` | `configs` | Experiment & sweep YAML configs |
| `data_dir` | `data` | Dataset archive, metadata, split indices |
| `results_dir` | `results` | All experiment outputs |
| `runs_dir` | `results/runs` | Per-run telemetry JSON files |
| `tables_dir` | `results/tables` | Generated Markdown & CSV tables |
| `figures_dir` | `results/figures` | Saved PNG figures & curves |
| `checkpoints_csv` | `results/checkpoints.csv` | SHA-256 checkpoint ledger |
| `predictions_md` | `results/predictions.md` | Pre-registered study hypotheses |
| `npz_path` | `data/imagenet10_64x64.npz` | Packed 64x64 dataset archive |
| `splits_json_path` | `data/splits.json` | Split index export JSON |
| `meta_json_path` | `data/dataset_meta.json` | Dataset preprocessing metadata |
| `checksum_path` | `data/checksums.json` | Dataset integrity checksums |
| `train_idx_path` | `data/train_indices.npy` | Full TRAIN indices |
| `val_idx_path` | `data/val_indices.npy` | Stratified VAL indices |
| `test_idx_path` | `data/test_indices.npy` | Official ILSVRC TEST indices |
| `train_10pct_idx_path` | `data/train_10pct_indices.npy` | Stratified 10% TRAIN indices |

---

## Typed State & Output Containers

### `LatentOutput`

```python
@dataclass
class LatentOutput:
    z: Any
    mu: Any | None = None
    logvar: Any | None = None
    x_recon: Any | None = None
```

Structured representation output returned by `BaseAutoencoder.encode()` and `BaseAutoencoder.forward()`. Deterministic autoencoders set `z` and `x_recon`; variational autoencoders (`ConvVAE`) also populate `mu` and `logvar`.

---

### `StepOutput`

```python
@dataclass
class StepOutput:
    loss: Any
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
```

Uniform contract returned by `MadGanModule.training_step()` and `MadGanModule.validation_step()`.

**Parameters / Attributes**
- **loss** (`torch.Tensor | None`): Differentiable scalar loss tensor (`Trainer` calls `.backward()` on it when `manual_optimization=False`).
- **metrics** (`dict[str, Any]`): Per-step scalars (e.g. `{"train_loss": ...}` or `{"val_loss": ...}`).
- **artifacts** (`dict[str, Any]`): Detached batch outputs forwarded to `Metric.update(...)` during evaluation (e.g. `{"x_recon": ..., "x_true": ..., "latents": ...}` or `{"logits": ..., "targets": ...}`).

---

### `TrainState`

```python
@dataclass
class TrainState:
    epoch: int = 0
    global_step: int = 0
    best_metric: float = float("inf")
    monitor_name: str = "val_loss"
    monitor_mode: str = "min"
    no_improve_evals: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    total_train_time_sec: float = 0.0
    peak_gpu_bytes: int = 0
    stop_training: bool = False
    optimizers: dict[str, Any] = field(default_factory=dict)
    schedulers: dict[str, Any] = field(default_factory=dict)
    eval_artifacts: dict[str, Any] = field(default_factory=dict)
```

Mutable training loop state persisted inside `Checkpointer` snapshots and passed to every `training_step`, `validation_step`, and `Callback` hook.

---

### `RunResult`

```python
@dataclass
class RunResult:
    run_id: str
    status: str
    metrics: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    checkpoint_path: str | None = None
    checkpoint_sha256: str | None = None
    run_record_path: str | None = None
    artifacts_dir: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)
```

Returned by `Trainer.fit()`, `MadGanModule.fit()`, `mg.run()`, and `mg.finish()`. Evaluating a `RunResult` in a Jupyter/Colab cell renders an HTML property table (`_repr_html_()`).

**Methods**
- `plot(*, val_key: str | None = None, title: str | None = None, figsize: tuple[float, float] | None = None, save_path: str | Path | None = None, show: bool = True) -> Any`  
  Plot `train_loss` and validation metric curves from `history`, adding a dedicated `KL Divergence` panel whenever `val_kl` or `train_kl` is present and an Active Latent Units `(%)` panel when `active_units` and `latent_dim` are present (rendering up to 3 side-by-side panels). Auto-selects `val_neg_elbo_beta1` before `val_mse` for VAEs so training/validation ELBO share the same per-image scale. Automatically switches the x-axis from `epoch` to `global_step` for sub-epoch `eval_every_steps` runs. Raises `ValueError` if `history` is empty. Returns the Matplotlib `Figure` when `show=False`, else `None`.
- `__str__() -> str`: ASCII representation of the summary table.
- `_repr_html_() -> str`: HTML representation of the summary table.

**Examples**
```python
res = ae.fit(data, max_epochs=10, seed=47)
res.plot(save_path="results/figures/ae_demo_curves.png", show=False)
```

---

## Open Registries

### `Registry`

```python
class Registry:
    def __init__(self, name: str) -> None
```

Named open extension point mapping string type keys to classes or builder functions (used by YAML configs and factories without hardcoded `if/elif` chains).

**Methods**
- `register(name: str, *, override: bool = False) -> Callable[[T], T]`: Decorator registering a target under `name`. Raises `ValueError` on duplicate key unless `override=True`.
- `get(name: str) -> Any`: Return the registered callable for `name` (or raise `KeyError`).
- `build(cfg_or_name: str | dict[str, Any], **kwargs: Any) -> Any`: Instantiate a registered target from a string name or a config dict containing `"type"` plus constructor kwargs (extra `**kwargs` take precedence).
- `list() -> list[str]` / `keys() -> list[str]`: Sorted list of registered keys.
- Supports `name in reg`, `reg[name]`, and `len(reg)`.

### Pre-Configured Global Registries

| Registry | Initial Registered Keys | Defined / Populated In |
|---|---|---|
| `MODELS` | `conv_ae`, `encoder_classifier`, `linear_probe`, `mlp_probe`, `resnet18` | `madgan.models.registry` |
| `HEADS` | `flatten`, `gap`, `latent` | `madgan.models.heads` |
| `LOSSES` | `ae_mse`, `cross_entropy` | `madgan.losses.reconstruction` |
| `OPTIMIZERS` | `adam`, `adamw`, `nadam`, `rmsprop`, `sgd` | `madgan.optim.factories` |
| `SCHEDULERS` | `cosine`, `none`, `step` | `madgan.optim.factories` |
| `METRICS` | `active_units`, `classification`, `reconstruction_mse` | `madgan.metrics` |
| `CALLBACKS` | `[]` *(open for user/M2 callbacks)* | `madgan.core.registry` |

---

## Serialization & Cloning

### `SerializableMixin`

```python
class SerializableMixin
```

Keras-style config round-trip (`get_config` / `from_config`) paired with scikit-learn-style parameter inspection and mutation (`get_params` / `set_params`). Any constructor argument present in `__init__` must be stored as a matching public attribute (or handled in a custom `get_config()` override); nested `SerializableMixin` objects are automatically tagged with `__madgan_class__` and reconstructed recursively.

**Methods**
- `get_config() -> dict[str, Any]`: Return a strictly JSON-serializable config dictionary for this object graph.
- `from_config(config: dict[str, Any]) -> T` *(classmethod)*: Reconstruct an instance from a `get_config()` dict.
- `get_params(deep: bool = True) -> dict[str, Any]`: Return constructor arguments; when `deep=True`, flattens nested `SerializableMixin` parameters as `"sub__param"`.
- `set_params(**params: Any) -> SerializableMixin`: Set top-level or `"sub__param"` attributes in place and return `self`.

---

### `clone`

```python
clone(obj: T) -> T
```

Return a fresh, un-trained copy of a `SerializableMixin` instance by calling `type(obj).from_config(deepcopy(obj.get_config()))` (falls back to `copy.deepcopy(obj)` for plain objects).

**Examples**
```python
ae_copy = mg.clone(ae)  # identical hyperparameters, freshly initialized weights
```

---

## Notebook & Terminal Display

### `DisplayTable`

```python
class DisplayTable(list):
    def __init__(
        self,
        rows: Sequence[dict[str, Any]] = (),
        *,
        columns: Sequence[tuple[str, str]] | None = None,
        title: str | None = None,
        subtitle: str | None = None,
        footnote: str | None = None,
        subtables: Sequence[DisplayTable] | None = None,
        formatters: Mapping[str, Callable[[Any], str]] | None = None,
        highlight_row: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None
```

Zero-dependency `list[dict]` subclass used across `mg.status`, `mg.describe`, `mg.show_sweep`, `RunResult`, and `ImageNet10DataModule`. Because it subclasses `list`, callers can index (`tbl[0]`), iterate, slice, or call `json.dumps(tbl)` directly while notebooks render styled dark/light-adaptive HTML tables.

**Parameters**
- **rows** (`Sequence[dict[str, Any]]`): Row records.
- **columns** (`Sequence[tuple[str, str]] | None`): Explicit `(key, header)` pairs; inferred in order of first appearance if `None`.
- **title / subtitle / footnote** (`str | None`): Optional header caption, subheader, and footer line.
- **subtables** (`Sequence[DisplayTable] | None`): Nested child tables rendered below the main table.
- **formatters** (`Mapping[str, Callable[[Any], str]] | None`): Per-column value formatters overriding default number formatting.
- **highlight_row** (`Callable[[dict[str, Any]], bool] | None`): Predicate highlighting matching HTML rows (e.g., sweep winner or `TOTAL` row).

**Methods**
- `_repr_html_() -> str`: Render dark/light-adaptive HTML table (escaping all values with `html.escape`).
- `to_markdown() -> str`: Render GitHub-Flavored Markdown table(s).
- `to_dataframe() -> pandas.DataFrame`: Convert to a `pandas.DataFrame` (imports `pandas` lazily).
- `__str__() -> str`: Clean aligned ASCII table for terminals and logs.

---

### `RichText`

`from madgan.core.display import RichText`

```python
class RichText:
    def __init__(self, text: str, *, html_obj: Any = None) -> None
```

Composition wrapper around plain ASCII `text` that delegates `_repr_html_()` to `html_obj` in Jupyter/Colab notebooks without subclassing `str` (avoiding Colab's built-in `str` formatter priority quirk). Returned by [`MadGanModule.summary()`](models.md#madganmodule).

**Methods & Special Protocols**
- `__str__() -> str` / `__repr__() -> str`: Return `self.text` so `print(obj)` prints ASCII cleanly.
- `__contains__(item: str) -> bool` / `__len__() -> int`: Support `"Total params:" in summary` and `len(summary)`.
- `_repr_html_() -> str`: Render `html_obj._repr_html_()` or `<pre>...</pre>` fallback.

---

## Reproducibility & Atomic I/O

| Function | Signature | Description |
|---|---|---|
| `set_seed` | `(seed: int) -> None` | Seeds Python `random`, NumPy, PyTorch CPU & all CUDA devices, and sets `cudnn.deterministic=True`, `cudnn.benchmark=False`. |
| `get_rng_state` | `() -> dict[str, Any]` | Captures Python, NumPy, PyTorch CPU, and CUDA RNG states into a dict for checkpointing. |
| `set_rng_state` | `(state: dict[str, Any] | None) -> None` | Restores multi-backend RNG states from a `get_rng_state()` snapshot. |
| `atomic_write_file` | `(target_path: str | Path, write_fn: Callable[[Path], None]) -> None` | Writes to a hidden temporary file in `target_path.parent` via `write_fn(tmp_path)` and atomically swaps via `os.replace`. |
| `sha256_file` | `(path: str | Path, chunk_size: int = 1048576) -> str` | Computes lowercase SHA-256 hex digest using 1 MB streaming chunks. |
