# `madgan` API Reference

**Version:** `mg.__version__ == "0.1.0"`  
**Package:** `import madgan as mg`  
**Repository Layout:** PEP 517 (`src/madgan/`) with console script `madgan`

`madgan` is a modular PyTorch representation-learning, classification, and experiment-orchestration library built around a three-level progressive-disclosure API:

```mermaid
flowchart LR
    L1["Level 1: Configs, Sweeps & CLI\nmg.run, mg.run_study, mg.describe, mg.show_sweep, madgan CLI"]
    L2["Level 2: Composable Modules & Data\nConvEncoder, ConvDecoder, ConvAE, EncoderClassifier\n.summary(), .fit(), .evaluate(), .predict()"]
    L3["Level 3: Custom Blocks & Registries\nMadGanBlock, MadGanModule, BaseAutoencoder, BaseClassifier\nCallback, Metric, MODELS / LOSSES / OPTIMIZERS"]

    L1 -->|"builds configs & delegates to"| L2
    L2 -->|"subclasses & hooks into"| L3
```

---

## Module Reference

| Page | Namespace | Summary |
|---|---|---|
| [core.md](core.md) | `madgan.core` | YAML configuration loading, dotted overrides, `run_id` collision guards, registries, `SerializableMixin` / `clone`, typed outputs (`LatentOutput`, `StepOutput`, `TrainState`, `RunResult`), `DisplayTable` / `RichText`, RNG state, and atomic I/O. |
| [data.md](data.md) | `madgan.data` & `madgan.data.preprocessing` | Split-safe `ImageNet10DataModule`, `LatentDataModule`, TRAIN-only `LatentScaler`, session RAM NPZ caching, `preview` / `preview_reconstructions`, and the raw ILSVRC-2012 subset builder and verification pipeline. |
| [models.md](models.md) | `madgan.models` | `MadGanBlock`, `MadGanModule`, `BaseAutoencoder`, `BaseClassifier`, convolutional blocks (`ConvEncoder`, `ConvDecoder`, `ConvDownBlock`, `ConvUpBlock`), `ConvAE`, `ConvVAE`, classification heads (`GAPHead`, `FlattenHead`, `LatentHead`), `EncoderClassifier`, `ResNet18Classifier`, and frozen probes (`LinearProbe`, `MLPProbe`, `StandardizedProbe`). |
| [losses_optim_metrics.md](losses_optim_metrics.md) | `madgan.losses`, `madgan.optim`, `madgan.metrics` | Registered losses (`AELoss`, `VAELoss`, `CrossEntropyLossWrapper`), optimizer and scheduler factories, stateful Keras-style metrics (`ReconstructionMSEMetric`, `VAEELBOMetric`, `ActiveUnitsMetric`, `ClassificationMetrics`, `MeanMetric`), `METRIC_SPECS`, confusion matrices, and the 3-seed comparison rule. |
| [engine.md](engine.md) | `madgan.engine` | Unified epoch/step `Trainer`, object-graph `Checkpointer`, telemetry `RunTracker`, priority-ordered `Callback` lifecycle (`EarlyStoppingCallback`, `KLWarmupCallback`, `CheckpointCallback`, `ReconGridArtifactCallback`, `LiveNotebookCallback`, `TensorBoardCallback`, `ProgressCallback`, `RunRecordCallback`), and GPU/latency helpers. |
| [experiments.md](experiments.md) | `madgan.experiments` | Level-1 runner (`run`, `status`, `finish`), multi-run sweeps & trial suites (`run_study`, `run_classifier_suite`, `summarize_sweep`, `extract_and_cache_latents`), interactive inspection (`describe`, `show_sweep`), model-agnostic `evaluate_checkpoint`, and adaptive `TableSpec` reporting (`generate_report`). |
| [analysis.md](analysis.md) | `madgan.analysis` | Implemented VAL-only Milestone 1 latent-space visualization and diagnostics (`plot_class_examples`, `plot_latent_projection`, `plot_latent_traversals`, `plot_latent_interpolations`, `analyze_class_overlap`, plus CLI). |
| [cli_and_configs.md](cli_and_configs.md) | `madgan.cli` & `configs/` | `madgan` CLI subcommands (`run`, `sweep`, `eval`, `status`, `finish`, `report`), `python -m madgan.data.preprocessing`, YAML config schemas (`conv_ae`, `conv_vae`, sweeps, classifiers), environment variables, and Level-3 extension recipes. |

---

## Library Conventions

1. **Tensor Shape & Range:** Image tensors passed into `MadGanModule` models follow PyTorch `(N, C, H, W)` layout with `float32` pixel values in `[0.0, 1.0]`. Raw `.npz` archives store `uint8` `(N, H, W, 3)` images (or encoded image bytes) and convert on read via `uint8_hwc_to_float_chw`.
2. **Strict `TEST` Split Isolation:** Both [`ImageNet10DataModule`](data.md#imagenet10datamodule) and [`LatentDataModule`](data.md#latentdatamodule) raise `PermissionError` if `test_loader()` or `split="test"` evaluation/preview is requested without `allow_test=True`. Exploratory analysis functions in [`madgan.analysis`](analysis.md) enforce `split="val"` unconditionally.
3. **Automatic Device Resolution (`device="auto"`):** Trainer and runner APIs resolve `"auto"` via [`resolve_device`](engine.md#resolve_device) (`cuda` when `torch.cuda.is_available()`, otherwise `cpu`).
4. **Keras-Style Serialization & scikit-learn Cloning:** [`MadGanModule`](models.md#madganmodule), [`MadGanBlock`](models.md#madganmodule), and [`ImageNet10DataModule`](data.md#imagenet10datamodule) inherit [`SerializableMixin`](core.md#serializablemixin) (`get_config`, `from_config`, `get_params`, `set_params`) and work with [`clone`](core.md#clone). Saved `.pt` checkpoints store `model_class` and `model_config` so `MadGanModule.load_checkpoint(path)` reconstructs any subclass without hardcoding model names.
5. **Rich Notebook Display:** Inspection helpers (`mg.describe`, `mg.status`, `mg.show_sweep`, `model.summary`, `RunResult`, `ImageNet10DataModule`) return [`DisplayTable`](core.md#displaytable) or [`RichText`](core.md#richtext) objects that render HTML tables in Jupyter/Colab while preserving plain `str` / `list[dict]` compatibility in terminals and JSON logs.
6. **Zero Import-Time Disk I/O:** Importing `madgan` does not read `configs/base.yaml`, touch the filesystem, or call `matplotlib.use("Agg")`. Config files and plotting backends are resolved lazily when functions are called.

---

## Quickstart Examples

### Level 2 — Composable PyTorch / Keras-Style Python API

```python
import madgan as mg

# 1. Load stratified dataset splits (TEST stays guarded unless allow_test=True)
data = mg.ImageNet10DataModule("data/imagenet10_64x64.npz", batch_size=128, seed=47).setup()
data.preview(split="train")

# 2. Compose encoder, decoder, and autoencoder blocks
encoder = mg.ConvEncoder(channels=(32, 64, 128, 256))
decoder = mg.ConvDecoder(latent_dim=128, channels=(256, 128, 64, 32))
ae = mg.ConvAE(encoder=encoder, decoder=decoder, latent_dim=128)
ae.summary(input_size=(3, 64, 64))

# 3. Train in memory (no artifacts written unless run_dir= is passed) & evaluate on VAL
run_res = ae.fit(data, max_epochs=5, seed=47)
run_res.plot()
ae.preview_reconstructions(data, split="val")
val_metrics = ae.evaluate(data, split="val")

# 4. Downstream classifier reusing an isolated deep copy of ae.encoder
clf = mg.EncoderClassifier(ae.encoder, head_type="gap", freeze_encoder=False)
clf.fit(data, max_steps=500, eval_every_steps=100)
```

### Level 1 — Declarative Configs, Sweeps & Reporting

```python
import madgan as mg

# Inspect a sweep plan + live Drive status before launching training
mg.describe("configs/sweeps/m1_ae_sweep.yaml", results_root="results")

# Run (or resume) selected sweep entries sharing an in-memory NPZ cache
report = mg.run_study(
    "configs/sweeps/m1_ae_sweep.yaml",
    only=["m1_ae_d128", "m1_ae_d512"],
    partial=True,
    results_root="results",
)

# Inspect summary table, overlaid validation curves, and aligned 10-class reconstructions
mg.show_sweep(report, results_root="results")

# Run a single config with guarded overrides (auto-suffixed __ov_<hash8>)
custom_res = mg.run(
    "configs/m1_ae_d128.yaml",
    overrides={"model.latent_dim": 64, "train.epochs": 5},
    member="mostafa",
)
```

### Unified `madgan` CLI

```bash
madgan run configs/m1_ae_d128.yaml -o model.latent_dim=64 -o train.epochs=5 --dry-run
madgan sweep configs/sweeps/m1_ae_sweep.yaml --only m1_ae_d128 m1_ae_d512 --partial
madgan status
madgan finish m1_ae_d512
madgan eval artifacts/m1_ae_d512/best.pt --split val --verify-sha256
madgan report --results-root results
```
