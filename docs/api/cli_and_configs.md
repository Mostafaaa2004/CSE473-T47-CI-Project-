# CLI Reference, YAML Config Schemas & Extending `madgan`

This guide covers the unified `madgan` console script (`madgan.cli`), the dataset preprocessing CLI, YAML experiment/sweep schemas, environment variables, and Level-3 extension patterns for Milestone 1/2 components (custom `BaseAutoencoder` variants, Milestone 2 classifiers, custom `Callback`s).

---

## Contents

- [Unified `madgan` CLI](#unified-madgan-cli)
- [Dataset Preprocessing CLI](#dataset-preprocessing-cli)
- [Legacy Compatibility Wrapper (`scripts/run_study.py`)](#legacy-compatibility-wrapper)
- [YAML Config Schemas & Override Guard](#yaml-config-schemas--override-guard)
- [Environment Variables](#environment-variables)
- [Level-3 Extension Recipes](#level-3-extension-recipes)

---

## Unified `madgan` CLI

Defined in [pyproject.toml](../../pyproject.toml) as `[project.scripts] madgan = "madgan.cli:main"` (also runnable as `python -m madgan.cli`).

### Subcommands

| Subcommand | Description | Key Flags |
|---|---|---|
| `madgan run <config>` | Run or resume a single experiment YAML or 8-trial classifier suite. | `-o/--override key=val` *(repeatable)*, `--data-root`, `--results-root`, `--member`, `--ae-checkpoint`, `--device`, `--no-tensorboard`, `--no-live-plot`, `--dry-run` |
| `madgan sweep <sweep_yaml>` | Execute or resume a sweep YAML in-process sharing RAM `.npz` cache. | `--only RUN ...`, `--partial`, `-o/--override key=val`, `--data-root`, `--results-root`, `--member`, `--ae-checkpoint`, `--device`, `--no-tensorboard`, `--no-live-plot`, `--dry-run` |
| `madgan eval <checkpoint>` | Evaluate a `.pt` path or `checkpoint_id` on VAL or TEST. | `--split val\|test` *(required)*, `--verify-sha256`, `--save-cm`, `--update-run-record`, `--data-root`, `--results-root`, `--device` |
| `madgan status` | Display status (`completed`, `interrupted`, `running`, `failed`) across all runs. | `--results-root`, `--data-root`, `--json` |
| `madgan finish <run_id>` | Finalize an interrupted run from `best.pt` / `last.pt` and register SHA-256. | `--results-root`, `--data-root`, `--device` |
| `madgan report` | Generate `table_1_1..1_4.csv`, `final_report.md`, and TEST confusion matrices. | `--results-root`, `--output-dir`, `--data-root` |

**CLI Examples**
```bash
# Validate model + loss + optimizer + scheduler wiring without training
madgan run configs/m1_ae_d128.yaml -o model.latent_dim=64 -o train.epochs=5 --dry-run

# Run only 2 runs from the AE sweep and emit a partial summary
madgan sweep configs/sweeps/m1_ae_sweep.yaml --only m1_ae_d128 m1_ae_d512 --partial

# Evaluate the winning checkpoint on TEST after all selection decisions are frozen
madgan eval m1_ae_d512_100pct_seed47 --split test --verify-sha256 --save-cm --update-run-record

# Inspect status as JSON for scripting
madgan status --results-root results --json
```

---

## Dataset Preprocessing CLI

```bash
# Run built-in synthetic smoke test (tests L/RGB/CMYK conversion, splits, and checksums)
python -m madgan.data.preprocessing --smoke-test

# Build the official 10-class 64x64 subset from raw ILSVRC-2012 files
python -m madgan.data.preprocessing \
  --input-root /kaggle/input/competitions/imagenet-object-localization-challenge \
  --output-dir /kaggle/working/data

# Optional dataset integrity check
python -m madgan.data.preprocessing.verify_dataset --data-dir data
```

---

## Legacy Compatibility Wrapper

[scripts/run_study.py](../../scripts/run_study.py) translates `--sweep` and `--run` flags directly into `madgan.cli` invocations:

```bash
python scripts/run_study.py --sweep configs/sweeps/m1_ae_sweep.yaml --run m1_ae_d128
python scripts/run_study.py --run m1_cls_finetune --ae-checkpoint results/artifacts/m1_ae_d512/best.pt
```

---

## YAML Config Schemas & Override Guard

### 1. Base Configuration ([`configs/base.yaml`](../../configs/base.yaml))

Every experiment YAML is deep-merged onto `base.yaml` (or the bundled `madgan/core/defaults.yaml` fallback):
- **`dataset`:** 10 classes (`label`, `synset`, `name`), `image_size: 64`, `image_channels: 3`, `max_train_per_class: 1300`, `max_npz_size_mb: 200.0`, `npz_filename: "imagenet10_64x64.npz"`, `excluded_filenames: []`.
- **`splits`:** `split_seed: 47`, `val_fraction: 0.10`, `ten_percent_fraction: 0.10`, `base_train_seed: 47`, `ten_percent_seeds: [47, 147, 247]`.
- **`augmentation`:** `random_horizontal_flip_p: 0.5`, `random_crop_size: 64`, `random_crop_padding: 4`, `random_crop_padding_mode: "reflect"`, `color_jitter_brightness/contrast/saturation: 0.15`.
- **`protocol`:** `max_classifier_steps: 4000`, `max_trials_per_model: 8`, `eval_every_steps: 100`, `early_stopping_patience_evals: 7`, `early_stopping_min_delta: 1.0e-4`, `active_unit_var_threshold: 0.01`.
- **`paths`:** `default_colab_drive_root`.

### 2. Single Autoencoder YAML

```yaml
run_id: "m1_ae_d128_denoise"
task: "ae"
seed: 47

model:
  type: "conv_ae"
  encoder_channels: [32, 64, 128, 256]
  latent_dim: 128
  leaky_relu_slope: 0.2

loss:
  type: "ae_mse"

optimizer:
  type: "adam"
  lr: 1.0e-3

scheduler:
  type: "none"

train:
  epochs: 40
  batch_size: 128
  noise_std: 0.15
  num_workers: 2
```

### 3. Single VAE YAML (`configs/m1_vae_d128_b1_wu.yaml`)

```yaml
run_id: "m1_vae_d128_b1_wu"
task: "vae"
seed: 47

model:
  type: "conv_vae"
  encoder_channels: [32, 64, 128, 256]
  latent_dim: 128
  leaky_relu_slope: 0.2

loss:
  type: "vae_elbo"
  beta: 1.0
  recon_type: "mse"

optimizer:
  type: "adam"
  lr: 1.0e-3

scheduler:
  type: "none"

train:
  epochs: 40
  batch_size: 128
  kl_warmup_epochs: 10
  noise_std: 0.0
  num_workers: 2
```

When `task: "vae"` and `train.kl_warmup_epochs > 0`, the runner automatically attaches `KLWarmupCallback(target_beta=loss.beta, warmup_epochs=train.kl_warmup_epochs)` and selects checkpoints by `val_neg_elbo_beta1` (`mode="min"`).

### 4. Classifier Trial-Suite YAML

```yaml
run_id: "m1_cls_finetune"
task: "classifier"   # or "probe" for LinearProbe / MLPProbe
seed: 47

model:
  type: "encoder_classifier"
  encoder_channels: [32, 64, 128, 256]
  head_type: "gap"
  freeze_encoder: false

loss:
  type: "cross_entropy"

optimizer:
  type: "adamw"

train:
  augment_train: true
  run_10pct_repeats: true
  is_ceiling_test_only: false
  selection_metric: "val_macro_f1"

trials:  # capped at protocol.max_trials_per_model = 8
  - {trial_id: "ft_t01", lr: 1.0e-3, backbone_lr_scale: 1.0, weight_decay: 1.0e-4, dropout: 0.2, batch_size: 128}
```

### 5. Sweep YAMLs (`configs/sweeps/m1_ae_sweep.yaml`, `configs/sweeps/m1_vae_sweep.yaml`)

```yaml
sweep_id: "m1_vae_sweep"
entrypoint: "madgan.cli"
runs:
  - "configs/m1_vae_d128_b1_wu.yaml"
  - "configs/m1_vae_d32_b1_wu.yaml"
  - "configs/m1_vae_d512_b1_wu.yaml"
  - "configs/m1_vae_d128_b025_wu.yaml"
  - "configs/m1_vae_d128_b4_wu.yaml"
  - "configs/m1_vae_d128_b1_nowu.yaml"
selection:
  metric: "val_neg_elbo_beta1"   # never test_*
  allowed_metrics:
    - "val_neg_elbo_beta1"
    - "val_mse"
    - "val_probe_macro_f1"
    - "manual_run_id"
  manual_run_id: null
```

### Override Collision Guard

Whenever overrides are passed to `mg.run()`, `mg.run_study()`, or `madgan run/sweep -o ...` **without** also overriding `run_id`, `resolve_run_id_with_overrides()` appends `__ov_<hash8>` to protect canonical benchmark directories in `results/artifacts/`. Pass `overrides={"run_id": "my_custom_name", ...}` when you intentionally want a custom folder name.

---

## Environment Variables

| Variable | Consumed By | Effect |
|---|---|---|
| `CI_PROJECT_ROOT` | [`get_paths`](core.md#get_paths) | Overrides default local repo root for `data/` and `results/` (used in Colab pointing to Google Drive). |
| `MADGAN_BASE_CONFIG` | [`load_base_config`](core.md#load_base_config) | Points to an alternate `base.yaml` when running outside the repository tree. |
| `TEAM_MEMBER` | [`RunTracker`](engine.md#telemetry-runtracker) | Default team member tag in `results/runs/*.json` when `member=` is omitted. |

---

## Level-3 Extension Recipes

### 1. Subclassing & Registering a Custom `BaseAutoencoder` (e.g., WAE / Custom VAE Variant)

`ConvVAE` and `VAELoss` are already built in and registered as `"conv_vae"` and `"vae_elbo"`. To experiment with a new variant (e.g., Wasserstein AE or custom bottleneck), subclass [`BaseAutoencoder`](models.md#baseautoencoder) and register it in [`MODELS`](core.md#registry):

```python
import torch
import torch.nn as nn
import madgan as mg

@mg.MODELS.register("custom_ae_variant")
class CustomAEVariant(mg.BaseAutoencoder):
    def __init__(self, encoder: mg.ConvEncoder, decoder: mg.ConvDecoder, latent_dim: int = 128):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.latent_dim = int(latent_dim)
        self.fc_mu = nn.Linear(encoder.out_dim, self.latent_dim)
        self.fc_logvar = nn.Linear(encoder.out_dim, self.latent_dim)

    def encode(self, x: torch.Tensor) -> mg.LatentOutput:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), -10.0, 10.0)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        return mg.LatentOutput(z=z, mu=mu, logvar=logvar)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x).mu

    def configure_metrics(self):
        return {
            "recon_mse": mg.ReconstructionMSEMetric(key="val_mse"),
            "vae_elbo": mg.VAEELBOMetric(recon_type="mse"),
            "active_units": mg.ActiveUnitsMetric(var_threshold=0.01),
        }

    def training_step(self, batch, state) -> mg.StepOutput:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        out = self(x)
        loss_dict = state._loss_fn(out, x)
        return mg.StepOutput(loss=loss_dict["loss"], metrics={"train_loss": float(loss_dict["loss"].item())})

    def validation_step(self, batch, state) -> mg.StepOutput:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        out = self(x)
        loss_dict = state._loss_fn(out, x, beta=1.0)
        return mg.StepOutput(
            loss=loss_dict["neg_elbo_beta1"],
            metrics={"val_loss": float(loss_dict["neg_elbo_beta1"].item())},
            artifacts={"x_recon": out.x_recon.detach(), "x_true": x.detach(), "mu": out.mu.detach(), "logvar": out.logvar.detach(), "latents": out.mu.detach()},
        )
```

### 2. Custom `BaseClassifier` (Milestone 2 Architectures)

Subclass [`BaseClassifier`](models.md#baseclassifier) and register with `@mg.MODELS.register("convnext_small")`:
- `BaseClassifier` already provides `training_step`, `validation_step`, `predict`, `predict_proba`, `configure_metrics` (`ClassificationMetrics`), and `default_fit_config` (`max_steps=4000, eval_every_steps=100`).
- Only `__init__(...)` (storing constructor params as attributes for `SerializableMixin`) and `forward(x)` returning `(N, num_classes)` logits are required.

### 3. Custom Resumable `Callback`

```python
class CustomMetricLogger(mg.Callback):
    priority = 60

    def __init__(self) -> None:
        self.best_seen = float("inf")

    def state_dict(self):
        return {"best_seen": self.best_seen}

    def load_state_dict(self, state):
        self.best_seen = float(state.get("best_seen", float("inf")))

    def on_eval_end(self, trainer, model, state, val_metrics):
        ...
```
