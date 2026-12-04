# `madgan.engine` — Unified Trainer, Checkpointer, RunTracker & Callbacks

**Imports:**
- Package import: `from madgan.engine import ...`
- Top-level re-exports on `import madgan as mg`: `Callback`, `CheckpointCallback`, `Checkpointer`, `EarlyStoppingCallback`, `LiveNotebookCallback`, `ProgressCallback`, `ReconGridArtifactCallback`, `RunRecordCallback`, `RunTracker`, `TensorBoardCallback`, `Trainer`, `measure_inference_time`.

`madgan.engine` implements a single execution engine shared by autoencoders, latent probes, image classifiers, and future generative models (`ConvVAE`, `VAEGAN`).

---

## Contents

- [Trainer & Runtime Helpers](#trainer--runtime-helpers)
- [Object-Graph Checkpointer & Persistence Helpers](#object-graph-checkpointer--persistence-helpers)
- [Telemetry (`RunTracker`)](#telemetry-runtracker)
- [Priority-Ordered Callback Lifecycle](#priority-ordered-callback-lifecycle)

---

## Trainer & Runtime Helpers

### `Trainer`

```python
class Trainer:
    def __init__(
        self,
        *,
        max_epochs: int | None = None,
        max_steps: int | None = None,
        eval_every_epochs: int | None = None,
        eval_every_steps: int | None = None,
        optimizer: Any | None = None,
        scheduler: Any | None = None,
        loss: Any | None = None,
        callbacks: list[Callback] | None = None,
        run_dir: str | Path | None = None,
        device: str | torch.device = "auto",
        stop_after_epoch: int | None = None,
        stop_after_steps: int | None = None,
        seed: int | None = None,
    ) -> None
```

Unified execution engine supporting both epoch-based budgets (`max_epochs`, `eval_every_epochs`) and step-based budgets (`max_steps`, `eval_every_steps`), single or multi-optimizer updates (`model.manual_optimization=True`), crash-safe resume, and deterministic `KeyboardInterrupt` / exception handling.

**Parameters**
- **max_epochs / max_steps** (`int | None`, default=`None`): Training budget. When both are `None`, defaults are read from `model.default_fit_config()` (`40 epochs` for AE, `4000 steps` for classifiers/probes).
- **eval_every_epochs / eval_every_steps** (`int | None`, default=`None`): Validation cadence (`1 epoch` or `100 steps` by default).
- **optimizer** (`Optimizer | dict | Callable | str | None`): Explicit PyTorch optimizer, `{name: opt}` dict, `callable(model)`, optimizer config dict/string for `build_optimizer`, or `None` to call `model.configure_optimizers()`.
- **scheduler** (`LRScheduler | dict | str | None`): Scheduler object or `build_scheduler` config. Stepped per batch when `max_steps` is set, or per epoch otherwise.
- **loss** (`nn.Module | dict | str | None`): Explicit loss module or config passed to `build_loss`; attached as `state._loss_fn`.
- **callbacks** (`list[Callback] | None`): Callbacks automatically sorted by ascending `priority`. When `run_dir` is set and no `CheckpointCallback` is provided, one is added automatically.
- **run_dir** (`str | Path | None`, default=`None`): Directory for `last.pt`, `best.pt`, `history.csv`, `done.json`. When `None`, runs purely in memory without writing files.
- **device** (`str | torch.device`, default=`"auto"`): `"auto"`, `"cpu"`, `"cuda"`, or `torch.device`.
- **stop_after_epoch / stop_after_steps** (`int | None`): Planned early-stop simulation checkpoints returning `RunResult(status="interrupted")` (useful for testing resume parity).
- **seed** (`int | None`, default=`None`): Calls `set_seed(seed)` before initializing training.

**Methods**
- `fit(model: Any, data: Any) -> RunResult`: Execute or resume training. Accepts an `ImageNet10DataModule`, `LatentDataModule`, `{"train": dl, "val": dl}` dict, or `(train_dl, val_dl)` tuple. Aggregates sample-weighted epoch averages of `train_loss` and any extra scalars returned in `step_out.metrics` (such as `train_recon_loss`, `train_kl`, `effective_beta`) into `state.history`. On `KeyboardInterrupt`, saves emergency state via `on_interrupt` hooks and re-raises. On unexpected exceptions, invokes `on_exception` and re-raises.
- `evaluate(model: Any, data: Any, split: str = "val", *, allow_test: bool = False) -> dict[str, Any]`: Evaluate on `"val"` (or `"test"` when `allow_test=True`). Computes validation/test metrics plus `"inference_ms_per_img"`. When `split="test"`, keys prefixed with `"val_"` are mapped to `"test_*"` (while keeping unprefixed aliases).

**Examples**
```python
from madgan.engine import CheckpointCallback, EarlyStoppingCallback, Trainer

trainer = Trainer(
    max_steps=4000,
    eval_every_steps=100,
    optimizer={"type": "adamw", "lr": 5e-4, "weight_decay": 1e-4},
    callbacks=[
        EarlyStoppingCallback(monitor="val_macro_f1", mode="max", patience_evals=7),
        CheckpointCallback("results/artifacts/probe_run", monitor="val_macro_f1", mode="max"),
    ],
)
result = trainer.fit(clf, data)
```

---

### `resolve_device` & `measure_inference_time`

```python
resolve_device(device: str | torch.device = "auto") -> torch.device
measure_inference_time(
    model: torch.nn.Module,
    loader: Any,
    device: torch.device,
    warmup_batches: int = 2,
) -> dict[str, float | int]
```

- `resolve_device("auto")`: Returns `cuda` if available else `cpu`.
- `measure_inference_time(...)`: Runs `warmup_batches` untimed forward passes, synchronizes CUDA if active, times every batch in `loader`, preserves `model.training` mode, and returns `{"total_sec", "ms_per_image", "num_images"}`.

---

## Object-Graph Checkpointer & Persistence Helpers

### `Checkpointer`

```python
class Checkpointer:
    def __init__(
        self,
        run_dir: str | Path,
        checkpoints_csv: str | Path | None = None,
        results_root: str | Path | None = None,
    ) -> None
```

Saves and restores full training state (`model_class`, `model_config`, `model_state_dict`, all `optimizers` and `schedulers`, `callbacks` via `state_dict`/`load_state_dict`, `TrainState`, multi-backend `rng_state`, `train_loader.generator` state, and `extra` metadata).

**Methods**
- `save(*, model, optimizers, schedulers, callbacks, state, train_loader=None, is_best=False, extra=None) -> Path`: Atomically write `last.pt` and `history.csv`; also write `best.pt` whenever `is_best=True` (or on first finite metric).
- `restore(*, model, optimizers, schedulers, callbacks, state, train_loader=None) -> dict[str, Any]`: Restore full object graph and RNG states from `last.pt`.
- `load_best_weights(model: Any) -> Path | None`: Load `best.pt` weights into `model` if present.
- `register_best(*, checkpoint_id, run_id, model_type, split_regime, seed, val_metric_name, val_metric_value) -> tuple[str | None, str | None]`: Compute SHA-256 of `best.pt` and upsert into `checkpoints.csv`.

### Artifact Layout Inside `results/artifacts/<run_id>/`

| File | Produced By | Purpose |
|---|---|---|
| `last.pt` | `Checkpointer.save` | Latest resumable object-graph snapshot |
| `best.pt` | `Checkpointer.save` | Snapshot at best monitored VAL score |
| `history.csv` | `write_history_csv` | Rewritten atomically per eval (zero duplicate rows on resume) |
| `done.json` | `mark_run_done` | Completion sentinel + final metrics/paths summary |
| `recon_grid.png` | `ReconGridArtifactCallback` / `finish` | 2-row 10-class VAL original vs. reconstruction PNG |
| `trials.csv` | `append_trial_row` | Per-trial validation metrics inside classifier suites |

### Persistence, SHA-256 & Trial Helpers (`madgan.engine`)

| Symbol | Signature / Definition | Description |
|---|---|---|
| `CHECKPOINT_CSV_FIELDS` | `['checkpoint_id', 'run_id', 'model_type', 'split_regime', 'seed', 'drive_rel_path', 'sha256', 'val_metric_name', 'val_metric_value', 'created_utc']` | Exact column schema for `results/checkpoints.csv`. |
| `get_run_paths` | `(run_dir) -> dict[str, Path]` | Returns `{"run_dir", "last_pt", "best_pt", "history_csv", "done_json"}`. |
| `check_run_status` | `(run_dir) -> tuple[str, Any]` | Returns `("done", summary)`, `("resume", last_pt_path)`, or `("fresh", None)`. |
| `save_checkpoint` | `(path, payload) -> None` | Atomically saves `.pt` payload with `os.fsync`. |
| `load_checkpoint` | `(path, map_location="cpu") -> dict[str, Any]` | Safe `torch.load(..., weights_only=False)` wrapper across PyTorch 2.x. |
| `write_history_csv` | `(csv_path, history) -> None` | Atomically rewrites `history.csv` from `state.history`. |
| `mark_run_done` | `(run_dir, summary) -> Path` | Atomically writes `done.json`. |
| `register_checkpoint` | `(csv_path, row_dict) -> dict[str, str]` | Atomically upserts row by `checkpoint_id` into `checkpoints.csv`. |
| `lookup_checkpoint` | `(csv_path, checkpoint_id) -> dict[str, str] | None` | Looks up registered row by `checkpoint_id`. |
| `verify_checkpoint_sha256` | `(ckpt_path, expected_sha256) -> bool` | Checks live file SHA-256 against expected digest. |
| `load_completed_trial_ids` | `(trials_csv_path) -> set[str]` | Returns completed `trial_id`s from `trials.csv` for crash resume. |
| `append_trial_row` | `(trials_csv_path, row_dict) -> None` | Atomically appends one finished trial row to `trials.csv`. |
| `get_current_peak_gpu_bytes` | `(device=None) -> int` | Current CUDA `max_memory_allocated` in bytes (`0` on CPU). |
| `update_peak_gpu_bytes` | `(prev_peak_bytes=0, device=None) -> int` | Running `max` across crash/resume sessions. |

---

## Telemetry (`RunTracker`)

```python
class RunTracker:
    def __init__(
        self,
        run_id: str,
        task: str,
        config: dict[str, Any],
        runs_dir: str | Path,
        member: str | None = None,
        repo_root: str | Path | None = None,
        model_type: str | None = None,
        suite_id: str | None = None,
        split_regime: str = "100pct",
        study_role: str | None = None,
        is_ceiling: bool = False,
        selection_metric: str | None = None,
        selection_mode: str | None = None,
    ) -> None

detect_hardware_info(device: torch.device) -> dict[str, str]
```

Creates and atomically updates `results/runs/<run_id>.json` with `member` (explicit > `$TEAM_MEMBER` > `git config user.name`), short `git_commit`, hardware metadata (`gpu_name`, `hardware`), config, timing, GPU memory, and final metrics.

**Methods:** `start(hardware_info=None, num_params=None, encoder_params=None)`, `update(**fields)`, `interrupt(**fields)`, `finish(**fields)`, `fail(error)`.

---

## Priority-Ordered Callback Lifecycle

Callbacks run in ascending `priority` order inside `Trainer`:

```mermaid
flowchart TD
    B["on_train_begin"] --> E_B["on_epoch_begin (15 KLWarmup)"]
    E_B --> S_B["on_step_begin"]
    S_B --> S_E["on_step_end"]
    S_E -->|eval cadence| EV_B["on_eval_begin"]
    EV_B --> EV_E["on_eval_end (10 EarlyStopping -> 20 Checkpoint -> 25 ReconGrid -> 50 Progress -> 80 RunRecord -> 90 Live/TB)"]
    EV_E --> E_E["on_epoch_end"]
    E_E -->|next epoch| E_B
    E_E -->|done| END["on_train_end"]
    S_E -->|SIGINT / stop_after| INT["on_interrupt"]
    S_E -->|Exception| EXC["on_exception"]
```

### `Callback` Base Class

```python
class Callback:
    priority: int = 50
    @property
    def state_key(self) -> str: ...
    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state: dict[str, Any]) -> None: ...
```

Hooks: `on_train_begin`, `on_train_end`, `on_epoch_begin`, `on_epoch_end`, `on_step_begin`, `on_step_end`, `on_eval_begin`, `on_eval_end`, `on_interrupt`, `on_exception`.

### Built-In Callbacks

| Callback | Priority | Constructor Parameters | Behavior & Stateful Resume |
|---|---|---|---|
| `EarlyStoppingCallback` | `10` | `(monitor="val_loss", *, mode="min", patience_evals=7, min_delta=1e-4)` | Tracks `best_score` & `no_improve_evals`; saves/restores via `state_dict()`; sets `state.stop_training = True` when patience expires. |
| `KLWarmupCallback` | `15` | `(target_beta=1.0, warmup_epochs=10)` | Registered as `"kl_warmup"`. `on_epoch_begin` updates `state.eval_artifacts["effective_beta"]` and `state._loss_fn.current_beta` linearly via `compute_beta(epoch)`; saves/restores `current_beta` cleanly across resume. |
| `CheckpointCallback` | `20` | `(run_dir, *, monitor="val_loss", mode="min", min_delta=0.0, checkpoints_csv=None, results_root=None, split_regime="100pct", checkpoint_id=None, run_id=None, model_type=None, seed=47, register_on_done=True, extra=None)` | Checks `done.json` / `last.pt` on `on_train_begin`; restores full state on resume; saves `last.pt` & `best.pt` on `on_eval_end`; reloads `best.pt`, runs final VAL evaluation + latency measurement (recording VAE metrics `val_kl`, `val_neg_elbo_beta1`, `val_recon_loss`, `beta`, `kl_warmup_epochs` when present), registers SHA-256, and writes `done.json` on `on_train_end`. |
| `ReconGridArtifactCallback` | `25` | `(*, recon_every=5, num_classes=10, run_id=None, output_dir=None, figures_dir=None)` | Computes the 10-class VAL reconstruction grid once per interval into `state.eval_artifacts["recon_grid"]` so downstream `LiveNotebookCallback` & `TensorBoardCallback` add **zero extra forward passes**. Writes `recon_grid.png` and `<run_id>_curves.png` (automatically plotting `val_neg_elbo_beta1` for VAEs) on `on_train_end`. |
| `ProgressCallback` | `50` | `(verbose=True, run_id=None)` | Renders `tqdm` epoch/step progress bar (or plain print fallback) with postfix VAL metrics. |
| `RunRecordCallback` | `80` | `(runs_dir, run_id, task, config, *, member=None, model_type=None, suite_id=None, split_regime="100pct", study_role=None, is_ceiling=False, selection_metric=None, selection_mode=None)` | Drives `RunTracker` across `start`, `update` (`history_summary.latest`), `interrupt`, `fail`, and `finish`. |
| `LiveNotebookCallback` | `90` | `(*, display_fn=None, enabled=None, run_id=None)` | Single in-place updating Colab/Jupyter dashboard (`Loss` preferring `val_neg_elbo_beta1` for VAEs, `Active Latent Units (%)`, and `10-Class VAL Reconstruction`), overlaying completed sweep runs as dashed reference curves. |
| `TensorBoardCallback` | `90` | `(log_dir, *, recon_every=5, writer=None)` | Logs `format_tb_tag(...)` scalars (including `train_recon_loss`, `train_kl`, `effective_beta`, and `val_*` metrics), `system/peak_gpu_mb`, `progress/epoch`, and `recon/val_10class` images indexed by `state.global_step` (so both epoch-based AEs/VAEs and step-based classifiers plot cleanly without step collisions). |

### Visualization Figure Helpers (`madgan.engine`)

| Function | Signature | Description |
|---|---|---|
| `stitch_recon_grid` | `(orig_chw, recon_chw, pad=4) -> Image.Image` | Stitches `N` original images over `N` reconstructions with `pad` px white spacing into one RGB `PIL.Image` (`684x140` for `N=10, 64x64`). |
| `save_loss_curves_png` | `(history, output_path, *, val_key="val_mse", ylabel="Per-Pixel MSE ([0, 1])", title="Autoencoder Reconstruction Loss") -> Path | None` | Atomically saves a clean Matplotlib PNG loss plot. |
