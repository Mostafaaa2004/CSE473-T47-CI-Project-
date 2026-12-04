# `madgan.experiments` — Runner, Sweeps, Describe, Evaluate & Reporting

**Imports:**
- Package import: `from madgan.experiments import ...`
- Top-level re-exports: all 26 symbols in `madgan.experiments.__all__` are available on `import madgan as mg` (plus builder helpers `build_model_from_cfg`, `build_optimizer_for_model`, `metric_mode`, `resolve_config_and_guard`, `resolve_image_datamodule`, `resolve_selection_and_monitor` in `madgan.experiments.runner` / `madgan.experiments`).

`madgan.experiments` implements the declarative Level-1 experimentation layer: running or resuming single configs, executing multi-run sweeps and 8-trial classifier suites, inspecting plans and completed sweeps (`describe`, `show_sweep`), evaluating arbitrary saved checkpoints (`evaluate_checkpoint`), and generating adaptive Milestone tables (`generate_report`).

---

## Contents

- [Single Run, Status & Manual Finalization (`runner.py`)](#single-run-status--manual-finalization)
- [Interactive Inspection & Sweep Visualization (`describe.py`)](#interactive-inspection--sweep-visualization)
- [Sweeps, Trial Suites & Latent Caching (`study.py`)](#sweeps-trial-suites--latent-caching)
- [Checkpoint Evaluation (`evaluate.py`)](#checkpoint-evaluation)
- [Adaptive Reporting (`report.py`)](#adaptive-reporting)

---

## Single Run, Status & Manual Finalization

### `run`

```python
run(
    cfg_or_path: str | Path | dict[str, Any],
    *,
    overrides: dict[str, Any] | None = None,
    data_root: str | Path | None = None,
    results_root: str | Path | None = None,
    member: str | None = None,
    device: str | torch.device = "auto",
    live_plot: bool = True,
    enable_tensorboard: bool = True,
    verbose: bool = True,
    data: Any = None,
    live_callback: LiveNotebookCallback | None = None,
    ae_checkpoint: str | Path | None = None,
    stop_after_epoch: int | None = None,
    stop_after_steps: int | None = None,
    extra_callbacks: list[Callback] | None = None,
    suite_id: str | None = None,
    split_regime: str = "100pct",
    study_role: str | None = None,
    is_ceiling: bool | None = None,
    enforce_trial_cap: bool = True,
    recon_every: int = 5,
) -> RunResult
```

Run or resume a single YAML experiment (autoencoder, VAE, classifier, or trial suite). When `cfg["trials"]` is non-empty, delegates automatically to [`run_classifier_suite()`](#run_classifier_suite).

**Parameters**
- **cfg_or_path** (`str | Path | dict[str, Any]`): Experiment YAML path or config dictionary.
- **overrides** (`dict[str, Any] | None`): Dotted or nested overrides (automatically guarded with `__ov_<hash8>` if `"run_id"` is not explicitly overridden).
- **data_root / results_root** (`str | Path | None`): Override project data/results folders (default via `get_paths()`).
- **member** (`str | None`): Team member name recorded in `results/runs/<run_id>.json`.
- **device** (`str | torch.device`, default=`"auto"`): Execution device.
- **live_plot / enable_tensorboard / recon_every**: Enable `LiveNotebookCallback`, `TensorBoardCallback`, and 10-class reconstruction snapshot interval.
- **data** (`Any`): Optional shared `ImageNet10DataModule` (or dict) reused across runs.
- **ae_checkpoint** (`str | Path | None`): Pretrained AE/VAE checkpoint passed into `encoder_classifier` or `probe` suites.
- **stop_after_epoch / stop_after_steps** (`int | None`): Planned interrupt checkpoints for crash-resume testing.
- **enforce_trial_cap** (`bool`, default=`True`): Enforce `len(trials) <= protocol.max_trials_per_model` (`8`).

**Returns**
- [`RunResult`](core.md#runresult) summarizing status, VAL metrics, best checkpoint path/SHA-256, and artifact directory.

---

### `status` & `format_status_table`

```python
status(
    results_root: str | Path | None = None,
    *,
    data_root: str | Path | None = None,
    print_table: bool = False,
) -> DisplayTable  # list[dict[str, Any]] subclass

format_status_table(rows: list[dict[str, Any]]) -> str
```

Inspect all initialized, running, interrupted, failed, and completed runs across `results/runs/*.json` and `results/artifacts/*/`. Automatically recovers `epoch`, `global_step`, and best VAL metric from `done.json`, `last.pt` / `best.pt`, or `history.csv`.

**Row Keys:** `run_id`, `status` (`"completed"`, `"interrupted"`, `"running"`, `"failed"`, `"initialized"`), `task`, `model_type`, `split_regime`, `epoch`, `global_step`, `best_metric_name`, `best_metric_value`, `has_last_pt`, `has_best_pt`, `has_done_json`, `run_dir`, `updated_utc`.

---

### `finish`

```python
finish(
    run_id: str,
    *,
    results_root: str | Path | None = None,
    data_root: str | Path | None = None,
    device: str | torch.device = "auto",
    data: Any = None,
) -> RunResult
```

Finalize an interrupted or plateaued run without resuming extra epochs/steps: loads `best.pt` (or `last.pt` if `best.pt` doesn't exist), runs final VAL evaluation, writes `recon_grid.png` and `<run_id>_curves.png`, registers `best.pt` SHA-256 in `checkpoints.csv`, writes `done.json`, and marks `results/runs/<run_id>.json` as `"completed"`. Safe and idempotent if `done.json` already exists.

---

### Runner Resolution Helpers

| Function | Signature | Description |
|---|---|---|
| `resolve_config_and_guard` | `(cfg_or_path, overrides=None, *, validate=True) -> tuple[dict, bool]` | Loads YAML/dict onto `base.yaml`, applies overrides, enforces `__ov_<hash8>` guard, and validates config. |
| `metric_mode` | `(metric_name: str) -> str` | Returns `"min"` or `"max"` via `METRIC_SPECS` (or name heuristics for `"loss"`, `"mse"`, `"kl"`, `"fid"`, `"kid"`). |
| `resolve_selection_and_monitor` | `(cfg: dict) -> tuple[str, str, str, str]` | Returns `(selection_metric, selection_mode, monitor_metric, monitor_mode)`. |
| `build_model_from_cfg` | `(cfg: dict, *, ae_checkpoint=None) -> MadGanModule` | Propagates `train.noise_std` and `ae_checkpoint` cleanly into `build_model`. |
| `build_optimizer_for_model` | `(model: MadGanModule, cfg: dict) -> Any` | Applies `model.parameter_groups(base_lr, backbone_lr_scale)` when defined. |
| `resolve_image_datamodule` | `(cfg, *, data=None, data_root=None, label_fraction=1.0, augment_train=False, batch_size=None, seed=None, num_workers=None)` | Reuses an existing `ImageNet10DataModule` (or its in-memory `_npz_data`) across runs without re-reading disk. |

---

## Interactive Inspection & Sweep Visualization

### `describe`

```python
describe(
    target: Any,
    *,
    overrides: dict[str, Any] | None = None,
    only: str | Iterable[str] | None = None,
    results_root: str | Path | None = None,
    data_root: str | Path | None = None,
    per_class: bool = False,
) -> Any
```

Read-only polymorphic inspector accepting:
1. **`ImageNet10DataModule`**: Delegates to `target.describe(per_class=per_class)`.
2. **`MadGanModule`**: Delegates to `target.summary()`.
3. **Sweep YAML/dict** (`runs:` list): Delegates to [`describe_sweep()`](#describe_sweep).
4. **Experiment YAML/dict**: Delegates to [`describe_run()`](#describe_run).

---

### `describe_sweep` & `describe_run`

```python
describe_sweep(
    sweep_or_path: str | Path | dict[str, Any],
    *,
    overrides: dict[str, Any] | None = None,
    only: str | Iterable[str] | None = None,
    results_root: str | Path | None = None,
    data_root: str | Path | None = None,
) -> DisplayTable

describe_run(
    cfg_or_path: str | Path | dict[str, Any],
    *,
    overrides: dict[str, Any] | None = None,
    results_root: str | Path | None = None,
    data_root: str | Path | None = None,
) -> DisplayTable
```

Preview resolved hyperparameters (including `KL Warmup` for VAE configs) before launching training. When `results_root` is passed, merges live disk state (`Status`, detailed `Progress` such as `"ep 18/40 (step 1620)"` or `"0/40 ep"`, and `VAL Metric`). On trial suites (`describe_run`), attaches a child `Trials` `DisplayTable`.

---

### `show_sweep`

```python
show_sweep(
    report_or_path: dict[str, Any] | str | Path,
    *,
    results_root: str | Path | None = None,
    show_images: bool = True,
    per_run: bool = False,
) -> DisplayTable | None
```

Display a completed (or partial) sweep summary JSON or `run_study()` return dictionary:
1. **Formatted Table:** Displays `Latent Dim`, `VAL MSE` (5 decimals), `Active Units`, `Inf (ms/img)` (3 decimals), `Train Time (s)` (1 decimal), `Peak GPU (MB)` (1 decimal), and automatically adds VAE columns (`Beta`, `Warmup`, `VAL -ELBO (b=1)`, `VAL KL`) when VAE runs are present; highlights the `★` winner row and prints winner checkpoint/SHA-256 in the footnote.
2. **Unified Comparison Curves (Notebooks):** Overlays all runs' validation and training curves from `history.csv` on shared axes with best-epoch `★` markers, adding a `Validation KL` panel automatically when `val_kl` is recorded.
3. **Unified Reconstruction Grid (Notebooks):** Aligns one shared clean `Original (VAL)` row with class headers above each run's reconstructed row (highlighting the winner). Set `per_run=True` to render individual per-run HTML cards instead, or `show_images=False` to return the `DisplayTable` programmatically.

---

## Sweeps, Trial Suites & Latent Caching

### `run_study`

```python
run_study(
    sweep_or_path: str | Path | dict[str, Any],
    *,
    overrides: dict[str, Any] | None = None,
    only: str | Iterable[str] | None = None,
    partial: bool = False,
    data_root: str | Path | None = None,
    results_root: str | Path | None = None,
    ae_checkpoint: str | Path | None = None,
    member: str | None = None,
    device: str | torch.device = "auto",
    live_plot: bool = True,
    enable_tensorboard: bool = True,
    verbose: bool = True,
    data: Any = None,
    enforce_trial_cap: bool = True,
    recon_every: int = 5,
    probe_scores: dict[str, float] | None = None,
) -> dict[str, Any]
```

Execute selected runs of a sweep YAML sequentially inside a single Python process while sharing the RAM `.npz` cache and overlaying completed curves onto `LiveNotebookCallback`, then produce `artifacts/<sweep_id>/<sweep_id>_summary.json` (selecting the winner by `selection.metric`, such as `"val_mse"` for AE or `"val_neg_elbo_beta1"` for VAE).

**Parameters**
- **only** (`str | Iterable[str] | None`): Filter runs by exact `run_id`, YAML stem, filename, or config path (raises `ValueError` if any filter fails to match).
- **partial** (`bool`, default=`False`): Passed to `summarize_sweep()` so subset sweeps return a partial winner without erroring on unrun configs.
- **probe_scores** (`dict[str, float] | None`): Optional `{run_id: macro_f1}` dictionary when the sweep YAML uses `selection.metric: "val_probe_macro_f1"`.

---

### `run_classifier_suite`

```python
run_classifier_suite(
    cfg_or_path: str | Path | dict[str, Any],
    *,
    overrides: dict[str, Any] | None = None,
    data_root: str | Path | None = None,
    results_root: str | Path | None = None,
    ae_checkpoint: str | Path | None = None,
    member: str | None = None,
    device: str | torch.device = "auto",
    data: Any = None,
    enforce_trial_cap: bool = True,
    verbose: bool = True,
    enable_tensorboard: bool = False,
) -> dict[str, Any]
```

Automated Milestone 1 Part 3 protocol runner:
1. Validates `len(trials) <= 8` (when `enforce_trial_cap=True`).
2. For `task="probe"`, extracts & caches frozen latents once via [`extract_and_cache_latents()`](#extract_and_cache_latents) and wraps probes in `StandardizedProbe` (scaling fitted strictly on `TRAIN`).
3. Runs all hyperparameter trials on `100%` TRAIN labels (`seed=47`, `max_steps=4000`, `eval_every_steps=100`, `patience=7`), appending each completed trial to `<run_id>_trials.csv`.
4. Selects `best_100pct` strictly by `VAL` metric (never TEST) and registers its `best.pt` in `checkpoints.csv`.
5. When `train.run_10pct_repeats=True`, re-runs the winning settings across `[47, 147, 247]` on `train_10pct_idx` and computes `summarize_repeats()` mean ± std.

---

### `extract_and_cache_latents`

```python
extract_and_cache_latents(
    ae_checkpoint: str | Path,
    data: ImageNet10DataModule | dict[str, np.ndarray],
    output_npz_path: str | Path,
    *,
    batch_size: int = 256,
    num_workers: int = 0,
    device: str | torch.device = "auto",
) -> Path
```

Load a frozen AE/VAE checkpoint once, call `ae.extract_features(x)` over un-augmented `train_idx`, `train_10pct_idx`, `val_idx`, and `test_idx`, and atomically cache `latent_dim`, `z_*`, and `y_*` arrays to `output_npz_path` (no-op if `output_npz_path` already exists).

---

### `summarize_sweep` & `apply_trial_overrides`

- `summarize_sweep(sweep_or_path, *, results_root=None, data_root=None, partial=False, probe_scores=None, overrides=None) -> dict[str, Any]`: Aggregates `done.json` / `*_summary.json` records under `results/artifacts/` and picks `"winner"` strictly via VAL metric (raises `ValueError` if `selection.metric` starts with `"test_"` or `FileNotFoundError` on missing runs when `partial=False`).
- `apply_trial_overrides(base_cfg: dict[str, Any], trial_cfg: dict[str, Any]) -> dict[str, Any]`: Merges shorthand trial keys (`lr`, `weight_decay`, `latent_dim`, `hidden_dim`, `dropout`, `head_type`, `batch_size`, `backbone_lr_scale`, dotted keys) cleanly into `base_cfg`.

---

## Checkpoint Evaluation

### `evaluate_checkpoint`

```python
evaluate_checkpoint(
    checkpoint: str | Path,
    split: str = "val",
    *,
    verify_sha256: bool = False,
    save_cm: bool = False,
    update_run_record: bool = False,
    data_root: str | Path | None = None,
    results_root: str | Path | None = None,
    device: str | torch.device = "auto",
    data: Any = None,
) -> dict[str, Any]
```

Model-agnostic checkpoint verifier and evaluator. Accepts either a `.pt` path or a `checkpoint_id` in `results/checkpoints.csv`:
- **SHA-256 verification:** When `verify_sha256=True`, verifies live file digest against `checkpoints.csv` and raises `ValueError` on mismatch or missing ledger entry.
- **Modality routing:** `resolve_eval_datamodule(model, extra, ...)` inspects `model.input_modality` (`"image"` vs. `"latent"`), applying saved `LatentScaler` stats automatically for raw probes or using built-in buffers for `StandardizedProbe`.
- **Confusion matrices & telemetry:** When `save_cm=True`, writes `<ckpt_id>_<split>_cm.txt` and `.png`. When `update_run_record=True`, writes `f"{split}_metrics"` into `results/runs/<run_id>.json`.

---

## Adaptive Reporting

### `ColumnSpec`, `TableSpec` & Built-In Milestone 1 Specs

```python
@dataclass(frozen=True)
class ColumnSpec:
    key: str
    header: str
    fmt: str = ".4f"
    source: str = "val_metrics"  # "root" | "config" | "val_metrics" | "test_metrics"
    always_show: bool = False
    fallback_keys: tuple[str, ...] = ()

@dataclass(frozen=True)
class TableSpec:
    table_id: str
    title: str
    columns: tuple[ColumnSpec, ...]
```

Built-in specs: `TABLE_1_1_SPEC` (Dataset & Splits), `TABLE_1_2_SPEC` (AE/VAE VAL Comparison with presence pruning for `Noise Std`, `Beta`, `VAL KL`, `VAL -ELBO (b=1)`), `TABLE_1_3_SPEC` (100%-label Classifiers & Probes), and `TABLE_1_4_SPEC` (10%-label Mean ± Std Repeats).

### Reporting Functions

| Function | Signature | Description |
|---|---|---|
| `load_run_records` | `(results_root) -> list[dict[str, Any]]` | Loads all `results/runs/*.json` records sorted by filename. |
| `build_adaptive_table` | `(records, spec) -> tuple[list[ColumnSpec], list[dict[str, str]]]` | Keeps `always_show` columns plus any optional column present in at least one record, formatting scalars and `{mean, std}` dicts. |
| `render_markdown_table` | `(columns, rows) -> str` | Renders adaptive columns + rows as GitHub-Flavored Markdown. |
| `select_best_run` | `(records, *, metric=None, higher_is_better=None) -> dict` | Selects best run strictly by VAL metric (raises `ValueError` if `metric` starts with `"test_"`). |
| `generate_report` | `(results_root, output_dir=None, *, data_root=None) -> dict[str, Any]` | Generates `table_1_1..1_4.csv`, `final_report.md`, `compare_models_by_std_rule()` verdicts across 10%-label classifiers, and TEST confusion matrix artifacts for the best fair classifier. |
