# `madgan.losses`, `madgan.optim`, & `madgan.metrics`

**Imports:**
- Package imports: `from madgan.losses import ...`, `from madgan.optim import ...`, `from madgan.metrics import ...`
- Top-level re-exports on `import madgan as mg`: `AELoss`, `VAELoss`, `CrossEntropyLossWrapper`, `build_loss`, `build_optimizer`, `build_scheduler`, `ActiveUnitsMetric`, `ClassificationMetrics`, `METRIC_SPECS`, `MeanMetric`, `Metric`, `MetricSpec`, `ReconstructionMSEMetric`, `VAEELBOMetric`, `compare_models_by_std_rule`, `format_tb_tag`, `summarize_repeats` *(note: standalone helper functions like `compute_top1_accuracy`, `compute_macro_f1`, `compute_confusion_matrix`, `evaluate_classification_metrics`, `format_confusion_matrix_ascii`, `save_confusion_matrix_png` are exported from `madgan.metrics`)*.

---

## `madgan.losses`

### `AELoss`

```python
class AELoss(nn.Module):
    def __init__(self, reduction: str = "mean") -> None
```

Registered as `"ae_mse"`. Computes per-pixel Mean Squared Error reconstruction loss over `[0, 1]` images:

$$\mathcal{L}_{\text{AE}}(\hat{x}, x) = \frac{1}{N C H W} \sum_{i=1}^{N} \lVert \hat{x}_i - x_i \rVert_2^2$$

**Parameters**
- **reduction** (`str`, default=`"mean"`): PyTorch `nn.MSELoss` reduction (`"mean"` or `"sum"`).

**`forward(outputs, targets) -> dict[str, torch.Tensor]`**
- **outputs** (`LatentOutput | dict[str, torch.Tensor] | torch.Tensor`): Model output (`outputs.x_recon`, `outputs["x_recon"]`, or tensor directly).
- **targets** (`torch.Tensor`): Ground-truth clean images `(N, 3, H, W)`.
- **Returns:** `{"loss": scalar_tensor, "recon_loss": scalar_tensor}`.

---

### `VAELoss`

```python
class VAELoss(nn.Module):
    def __init__(
        self,
        beta: float = 1.0,
        recon_type: str = "mse",
        free_bits: float = 0.0,
    ) -> None
```

Registered as `"vae_elbo"`. Computes per-image summed reconstruction loss plus closed-form diagonal Gaussian KL divergence so reconstruction and KL live on the same per-image scale:

$$\mathcal{L}_{\text{VAE}}(x) = \mathcal{L}_{\text{recon}}(\hat{x}, x) + \beta_{\text{eff}} \sum_{j=1}^{d} D_{\text{KL}}\!\left(q(z_j \mid x) \,\|\, \mathcal{N}(0, 1)\right)$$

**Parameters**
- **beta** (`float`, default=`1.0`): Target KL weight ($\beta \ge 0$). Also initializes `self.current_beta`.
- **recon_type** (`str`, default=`"mse"`): `"mse"` (per-image summed `F.mse_loss(..., reduction="sum") / N`) or `"bce"` (per-image summed binary cross-entropy on clamped `[1e-6, 1 - 1e-6]` reconstructions).
- **free_bits** (`float`, default=`0.0`): Optional minimum nat floor per latent dimension (`clamp(kl_per_dim, min=free_bits)`) applied to the optimization KL term.

**`forward(outputs, targets, *, beta=None) -> dict[str, torch.Tensor]`**
- **outputs** (`LatentOutput | dict[str, torch.Tensor]`): Must supply non-`None` `x_recon`, `mu`, and `logvar`.
- **beta** (`float | None`, default=`None`): Optional per-step override (e.g., annealed `effective_beta` or `1.0`); defaults to `self.current_beta`.
- **Returns:** `{"loss", "recon_loss", "kl_loss", "neg_elbo_beta1", "effective_beta"}`.

---

### `CrossEntropyLossWrapper`

```python
class CrossEntropyLossWrapper(nn.Module):
    def __init__(self) -> None
```

Registered as `"cross_entropy"`. Wraps `torch.nn.CrossEntropyLoss()` to return the dictionary contract `{"loss": scalar_tensor}` from `forward(logits, targets)`.

---

### `build_loss`

```python
build_loss(loss_cfg: dict[str, Any] | str | None) -> nn.Module
```

Instantiate a registered loss from `LOSSES` (`['ae_mse', 'cross_entropy', 'vae_elbo']`). Defaults to `"ae_mse"` if `loss_cfg is None`.

```python
import madgan as mg

loss_fn = mg.build_loss({"type": "ae_mse", "reduction": "mean"})
vae_loss = mg.build_loss({"type": "vae_elbo", "beta": 1.0, "recon_type": "mse"})
cls_loss = mg.build_loss("cross_entropy")
```

---

## `madgan.optim`

### `build_optimizer`

```python
build_optimizer(
    params: Iterable[Any],
    opt_cfg: dict[str, Any] | str,
) -> torch.optim.Optimizer
```

Instantiate a PyTorch optimizer registered in `OPTIMIZERS` from a string name or config dict `{"type": ..., ...}` (supporting both raw parameter iterables and parameter-group lists with per-group `lr`).

**Registered Optimizers (`OPTIMIZERS`)**

| Key | PyTorch Class | Defaults |
|---|---|---|
| `"adam"` | `torch.optim.Adam` | `lr=1e-3`, `betas=(0.9, 0.999)`, `weight_decay=0.0` |
| `"adamw"` | `torch.optim.AdamW` | `lr=1e-3`, `betas=(0.9, 0.999)`, `weight_decay=0.0` |
| `"sgd"` | `torch.optim.SGD` | `lr=1e-2`, `momentum=0.9`, `nesterov=True`, `weight_decay=0.0` |
| `"rmsprop"` | `torch.optim.RMSprop` | `lr=1e-3`, `alpha=0.99`, `momentum=0.0`, `weight_decay=0.0` |
| `"nadam"` | `torch.optim.NAdam` | `lr=1e-3`, `betas=(0.9, 0.999)`, `weight_decay=0.0` |

**Examples**
```python
opt = mg.build_optimizer(model.parameters(), {"type": "adamw", "lr": 5e-4, "weight_decay": 1e-3})
```

---

### `build_scheduler`

```python
build_scheduler(
    optimizer: torch.optim.Optimizer,
    sched_cfg: dict[str, Any] | str | None,
    total_steps: int | None = None,
) -> torch.optim.lr_scheduler.LRScheduler | None
```

Instantiate an optional learning-rate scheduler from `SCHEDULERS`. Returns `None` when `sched_cfg` is `None`, `""`, or `"none"`.

**Registered Schedulers (`SCHEDULERS`)**

| Key | PyTorch Class | Parameters & Behavior |
|---|---|---|
| `"none"` | *(none)* | Returns `None` (constant LR). |
| `"cosine"` | `CosineAnnealingLR` | `T_max` uses `t_max` if provided else `total_steps or 100`; `eta_min=0.0`. |
| `"step"` | `StepLR` | `step_size=10`, `gamma=0.1`. |

---

## `madgan.metrics`

### Stateful Keras-Style Metric Interface

```python
class Metric(ABC):
    def reset(self) -> None: ...
    def update(self, *args: Any, **kwargs: Any) -> None: ...
    def compute(self) -> dict[str, Any]: ...
```

All validation and evaluation passes inside [`Trainer`](engine.md#trainer) accumulate batch outputs via `reset()` -> `update(...)` -> `compute()`.

#### `ReconstructionMSEMetric`

```python
@METRICS.register("reconstruction_mse")
class ReconstructionMSEMetric(Metric):
    def __init__(self, key: str = "val_mse") -> None
```

Accumulates total squared pixel error and total element count (`x_true.numel()`) across batches so the returned `{key: mse}` matches exact dataset-wide element MSE regardless of partial final batches.

#### `VAEELBOMetric`

```python
@METRICS.register("vae_elbo")
class VAEELBOMetric(Metric):
    def __init__(self, recon_type: str = "mse") -> None
```

Accumulates batch reconstructions `x_recon`, clean targets `x_true`, posterior means `mu`, and clamped log-variances `logvar` over the validation split at fixed $\beta = 1.0$ so runs trained with different $\beta$ or warm-up schedules remain directly comparable.  
**Returns:** `{"val_recon_loss": float, "val_kl": float, "val_neg_elbo_beta1": float}` (exact sample-weighted dataset means).

#### `ActiveUnitsMetric`

```python
@METRICS.register("active_units")
class ActiveUnitsMetric(Metric):
    def __init__(self, var_threshold: float = 0.01) -> None
```

Concatenates encoded latents (`z` for AE, `mu` for VAE) across the split and counts dimensions $j$ whose variance across the split exceeds `var_threshold` ($\mathrm{Var}(z_j) > 0.01$):

$$\text{active\_units} = \sum_{j=1}^{d} \mathbb{1}\big(\mathrm{Var}_i(z_{i,j}) > \tau\big)$$

**Returns:** `{"active_units": int, "latent_dim": int, "active_unit_ratio": float}`.

#### `ClassificationMetrics`

```python
@METRICS.register("classification")
class ClassificationMetrics(Metric):
    def __init__(self, num_classes: int = 10, prefix: str = "val_") -> None
```

Accumulates batch logits `(N, C)` (or predicted label indices `(N,)`) and integer targets `(N,)` to compute:
- `f"{prefix}top1_acc"`: Overall fraction of exact matches.
- `f"{prefix}macro_f1"`: Unweighted mean of per-class F1 scores across all `num_classes`.
- `"confusion_matrix"`: `(num_classes, num_classes)` nested integer list (`rows = true`, `cols = predicted`).

#### `MeanMetric`

```python
class MeanMetric(Metric):
    def __init__(self, key: str = "loss") -> None
```

Weighted running scalar average returning `{key: avg}`.

---

### Metric Metadata Registry (`METRIC_SPECS` & `format_tb_tag`)

```python
@dataclass(frozen=True)
class MetricSpec:
    key: str
    display_name: str
    fmt: str = ".4f"
    higher_is_better: bool = True
    tb_tag: str | None = None

format_tb_tag(key: str) -> str
```

`METRIC_SPECS` provides canonical display titles, number formats, optimization directions (`min` vs. `max`), and TensorBoard tag mappings:

| Key | Display Name | Format | Direction | TensorBoard Tag |
|---|---|---|---|---|
| `train_loss` | Train Loss | `.6f` | lower | `loss/train` |
| `train_recon_loss` | Train Recon Loss | `.2f` | lower | `loss/train_recon` |
| `train_kl` | Train KL | `.2f` | lower | `loss/train_kl` |
| `effective_beta` | Effective Beta | `.3f` | higher | `train/beta` |
| `val_loss` | VAL Loss | `.6f` | lower | `loss/val` |
| `val_mse` | VAL MSE | `.6f` | lower | `loss/val_mse` |
| `val_recon_loss` | VAL Recon Loss | `.2f` | lower | `loss/val_recon` |
| `val_kl` | VAL KL | `.2f` | lower | `loss/val_kl` |
| `val_neg_elbo_beta1` | VAL -ELBO (b=1) | `.2f` | lower | `loss/val_neg_elbo_beta1` |
| `best_val_mse` | Best VAL MSE | `.6f` | lower | `loss/best_val_mse` |
| `val_top1_acc` | VAL Top-1 | `.4f` | higher | `val/top1_acc` |
| `val_macro_f1` | VAL Macro-F1 | `.4f` | higher | `val/macro_f1` |
| `test_loss` | TEST Loss | `.6f` | lower | `test/loss` |
| `test_top1_acc` | TEST Top-1 | `.4f` | higher | `test/top1_acc` |
| `test_macro_f1` | TEST Macro-F1 | `.4f` | higher | `test/macro_f1` |
| `active_units` | Active Units | `d` | higher | `latent/active_units` |
| `latent_dim` | Latent Dim | `d` | higher | `latent/dim` |
| `active_unit_ratio` | Active Ratio | `.4f` | higher | `latent/active_unit_ratio` |

If an unlisted key contains `"_"` (such as `"val_kl"`), `format_tb_tag` converts the first underscore to `"/"` (`"val/kl"`).

---

### Functional Classification, Confusion Matrix & Statistical Comparison Helpers

| Function | Signature | Description |
|---|---|---|
| `compute_top1_accuracy` | `(y_true, y_pred) -> float` | Fraction of exact label matches. |
| `compute_confusion_matrix` | `(y_true, y_pred, num_classes=10) -> np.ndarray` | `(C, C)` `int64` matrix (`rows=true`, `cols=predicted`). |
| `compute_macro_f1` | `(y_true, y_pred, num_classes=10) -> float` | Mean per-class F1 across all `num_classes`. |
| `evaluate_classification_metrics` | `(y_true, y_pred, num_classes=10) -> dict[str, Any]` | Returns `{"top1_acc", "macro_f1", "confusion_matrix"}`. |
| `format_confusion_matrix_ascii` | `(cm, classes=None) -> str` | Renders labelled ASCII confusion matrix table. |
| `save_confusion_matrix_png` | `(cm, output_path, title="TEST Confusion Matrix", classes=None) -> Path` | Atomically saves an annotated `Blues` heatmap PNG with class names (also exposes `plt` re-export when `matplotlib` is installed). |
| `summarize_repeats` | `(values) -> dict[str, float | int]` | Returns `{"mean", "std", "n"}` using sample std (`ddof=1` when `n > 1`). |
| `compare_models_by_std_rule` | `(name_a, scores_a, name_b, scores_b, higher_is_better=True) -> dict[str, Any]` | Implements the project statistical rule: declares a winner **only if** $\|\mu_A - \mu_B\| > \max(\sigma_A, \sigma_B)$; otherwise returns `winner="tie"`. |

**Examples**
```python
from madgan.metrics import compare_models_by_std_rule, summarize_repeats

probe_stats = summarize_repeats([0.61, 0.63, 0.62])
verdict = compare_models_by_std_rule(
    "finetune_10pct", [0.71, 0.73, 0.72],
    "baseline_10pct", [0.66, 0.68, 0.67],
)
print(verdict["verdict"])
```
