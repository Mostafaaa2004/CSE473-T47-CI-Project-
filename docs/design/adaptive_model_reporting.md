You can make `report.py` adaptive without adding `if model_type == ...` branches or editing it when you add `ConvVAE` or `VAEGAN` later by decoupling **what metrics exist** (owned by `Metric` / `RunRecordCallback`) from **how tables are rendered** (owned by `report.py`).

Here is the cleanest 3-part pattern that fits the `madgan` architecture:

---

### 1. Store Flat, Self-Describing Metrics in `results/runs/*.json`
Today, [report.py](file:///mnt/04048B17048B0ABE/Projects/AI/madgan/src/utils/report.py#L86-L117) hardcodes classifier keys (`b100['val_top1_acc']`, `b100['val_macro_f1']`). Instead, have `RunRecordCallback` (evolving [tracker.py](file:///mnt/04048B17048B0ABE/Projects/AI/madgan/src/engine/tracker.py#L85-L107)) persist:
- `task` (`"ae"`, `"vae"`, `"classifier"`, `"probe"`, `"vaegan"`) and `model_type`
- `selection_metric` + `selection_mode` (`"min"` for `"val_mse"` / `"val_neg_elbo_beta1"`, `"max"` for `"val_macro_f1"`)
- Flat `val_metrics` / `test_metrics` dicts emitted directly by the model's `Metric` objects:
  - `ConvAE` emits: `{"val_mse": ..., "active_units": ..., "latent_dim": ...}`
  - Future `ConvVAE` emits: `{"val_mse": ..., "val_kl": ..., "val_neg_elbo_beta1": ..., "active_units": ..., "latent_dim": ...}`

---

### 2. Define Declarative `ColumnSpec`s + Presence-Based Pruning
Instead of hardcoding table columns per model, define a `TableSpec` as a list of `ColumnSpec(key, header, fmt, source="val_metrics", required=False)`:

```python
@dataclass(frozen=True)
class ColumnSpec:
    key: str
    header: str
    fmt: str = ".4f"
    source: str = "val_metrics"  # or "config", "root", "test_metrics"
    always_show: bool = False
```

For example, **Table 1.2** declares the superset of representation-learning columns:
- `always_show=True`: `run_id`, `model.latent_dim`, `val_mse`, `active_units`, `total_train_time_sec`, `peak_gpu_mem_mb`
- `always_show=False`: `train.noise_std`, `model.beta`, `val_kl`, `val_neg_elbo_beta1`

When `report.py` builds the table from the loaded run JSONs:
1. **Drop any optional column whose value is missing (`None`) across all loaded runs** (and format individual missing cells as `"—"` if a table mixes `ConvAE` and `ConvVAE` runs).
2. **Result:**
   - On a **`ConvAE`-only** sweep, `beta`, `val_kl`, and `val_neg_elbo_beta1` are automatically omitted, leaving clean AE columns (`VAL MSE`, `Active Units`, etc.).
   - When **`ConvVAE`** runs are added later, those columns appear automatically with **zero changes to `report.py`**.

---

### 3. Let `Metric`s (or a Schema Registry) Supply Formatting & Winner Selection
- **Formatting & Direction:** Each stateful `Metric` in `madgan.metrics` can expose a small metadata dict (e.g., `display_name`, `fmt`, `higher_is_better`), or `report.py` can read a central `METRIC_SPECS` registry.
- **Winner Selection:** Instead of hardcoding `test_top1_acc` (the bug in current [report.py](file:///mnt/04048B17048B0ABE/Projects/AI/madgan/src/utils/report.py#L187)), `report.py` reads `selection_metric` from the run/sweep record (defaulting to `val_macro_f1` for classification, `val_mse` for AE, `val_neg_elbo_beta1` for VAE) and sorts using `higher_is_better`.
- **Pairwise Comparisons:** The `compare_models_by_std_rule()` function in [metrics.py](file:///mnt/04048B17048B0ABE/Projects/AI/madgan/src/utils/metrics.py#L88) already accepts `higher_is_better=True`—passing it from `METRIC_SPECS[metric].higher_is_better` makes statistical verdicts adaptive too.

This keeps `report.py` completely **data-driven**: adding a new model or metric in Phase 6 automatically updates the generated CSV/Markdown tables without touching reporting code.
