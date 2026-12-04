# CSE473 Computational Intelligence Project (Team T47) — `madgan`

**Course:** CSE473 Computational Intelligence, Ain Shams University (Team T47)  
**Goal:** Train a Convolutional Autoencoder from scratch on a 10-class 64x64 RGB subset of ImageNet-1k (Part A), evaluate downstream classification under 100% and 10% labeled regimes (Part B), and keep the architecture modular for Milestone 2 (`ConvVAE`, `VAE-GAN`, custom AdamW).

---

## 1. Quick Links (GitHub, Shared Drive & Notebooks)

- **GitHub Repo (library, configs, tests & notebooks):**
  https://github.com/Mostafaaa2004/CSE473-T47-CI-Project-
- **Shared Google Drive (`data/` and `results/` only):**
  https://drive.google.com/drive/folders/1jifb2dXVqpJI1cEsbHBz9zzgqOFl7ReM
- **Architecture Design Roadmap:**
  `docs/design/roadmap.md`
- **One-Click Google Colab / Kaggle Notebooks:**
  1. **Dataset Preparation (`00_data_fetching_and_preprocessing.ipynb`)**
  2. **Part A — Autoencoder (`01_autoencoder.ipynb`):**
     https://colab.research.google.com/github/Mostafaaa2004/CSE473-T47-CI-Project-/blob/main/notebooks/01_autoencoder.ipynb

---

## 2. Installation & Progressive Disclosure API

`madgan` is packaged using a PEP 517 `src/madgan/` layout (`pyproject.toml`) and exposes both a Python library API and a unified `madgan` CLI.

### Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
python -m madgan.data.preprocessing.build_subset --smoke-test
pytest -q
```

### Colab Setup (Cell 1 Pattern)

```python
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", REPO_DIR, "--no-deps"], check=True)
%load_ext autoreload
%autoreload 2
import madgan as mg
```

### Level 1 — High-Level Runner, Sweeps & CLI

```python
import madgan as mg

# Single config with dotted overrides (auto-guarded against canonical run_id collisions)
res = mg.run(
    "configs/m1_ae_d128.yaml",
    overrides={"model.latent_dim": 64, "train.noise_std": 0.1, "train.epochs": 5},
    member="mohammed",
)

# In-process session-cached sweep with optional filtering & partial summaries
summary = mg.run_study("configs/sweeps/m1_ae_sweep.yaml", only=["m1_ae_d128"], partial=True)

# Inspect or manually finalize interrupted/plateaued runs
mg.status(print_table=True)
mg.finish("m1_ae_d128")
```

Equivalent unified CLI (`madgan` and thin `scripts/run_study.py` wrapper):

```bash
madgan run configs/m1_ae_d128.yaml -o model.latent_dim=64 -o train.epochs=5
madgan sweep configs/sweeps/m1_ae_sweep.yaml --only m1_ae_d128 --partial
madgan eval m1_ae_d128_100pct_seed47 --split val --verify-sha256
madgan status
madgan finish m1_ae_d128
madgan report
```

### Level 2 — Composable PyTorch/Keras-Style Python API

```python
import madgan as mg

data = mg.ImageNet10DataModule("data/imagenet10_64x64.npz", batch_size=128, seed=47)
ae = mg.ConvAE(
    encoder=mg.ConvEncoder(channels=(32, 64, 128, 256)),
    decoder=mg.ConvDecoder(latent_dim=128, channels=(256, 128, 64, 32)),
)
print(ae.summary(input_size=(3, 64, 64)))

run = ae.fit(data)                 # in-memory by default unless run_dir= is passed
val_metrics = ae.evaluate(data, split="val")

# Deep-copies ae.encoder by default (share_encoder=False) so fine-tuning never mutates ae
clf = mg.EncoderClassifier(ae.encoder, head_type="gap", freeze_encoder=False)
clf.fit(data)                      # defaults to max_steps=4000, eval_every_steps=100
```

### Level 3 — Custom Training Step or Optimizer Override

```python
class CustomAE(mg.ConvAE):
    def training_step(self, batch, state):
        ...
```

---

## 3. Package Layout (`src/madgan/`)

| Module / Folder | Responsibility |
|---|---|
| `src/madgan/core/` | Zero-import-time YAML `config.py` + bundled `defaults.yaml`, dotted overrides, `__ov_<hash8>` guard, `types.py` (`LatentOutput`, `StepOutput`, `TrainState`, `RunResult`), open `Registry`, `SerializableMixin` / `clone()`, atomic I/O, and RNG state helpers. |
| `src/madgan/data/` | Autoreload-safe `_SESSION_NPZ_CACHE` (`_cache.py`), `ImageNet10Dataset`, `ImageNet10DataModule` (with `allow_test=True` TEST guard & synthetic mixing), `LatentScaler`, `LatentDataModule`, and `preprocessing/` (`transforms`, `splits`, `imagenet_io`, `build_subset`, `verify_dataset`). |
| `src/madgan/models/` | Pure structural `MadGanBlock` (`ConvDownBlock`, `ConvUpBlock`, `ConvEncoder`, `ConvDecoder`, `GAPHead`, `FlattenHead`, `LatentHead`), trainable `MadGanModule` facade, thin abstract `BaseAutoencoder` / `BaseClassifier`, `ConvAE`, `EncoderClassifier`, `ResNet18Classifier`, `LinearProbe`, `MLPProbe`, `StandardizedProbe`, and `MODELS` registry. |
| `src/madgan/losses/` & `src/madgan/optim/` | Open `LOSSES`, `OPTIMIZERS`, and `SCHEDULERS` registries (`ae_mse`, `cross_entropy`, `adam`, `adamw`, `sgd`, `rmsprop`, `nadam`, `cosine`, `step`). |
| `src/madgan/metrics/` | Stateful `Metric` ABC, `METRIC_SPECS`, `format_tb_tag`, `ReconstructionMSEMetric`, `ActiveUnitsMetric`, `ClassificationMetrics`, `summarize_repeats()`, and `compare_models_by_std_rule()`. |
| `src/madgan/engine/` | Unified `Trainer` (single/multi-optimizer, epoch & step schedules, `KeyboardInterrupt`/`BaseException` handling), object-graph `Checkpointer`, `RunTracker`, and priority-ordered `Callback`s (`CheckpointCallback`, `EarlyStoppingCallback`, `RunRecordCallback`, `ProgressCallback`, `ReconGridArtifactCallback`, `LiveNotebookCallback`, `TensorBoardCallback`). |
| `src/madgan/experiments/` | Level-1 `runner.py` (`run`, `status`, `finish`), `study.py` (`run_study`, `run_classifier_suite`, `summarize_sweep`, `extract_and_cache_latents`), model-agnostic `evaluate.py` (`evaluate_checkpoint`), and adaptive data-driven `report.py` (`ColumnSpec`, `TableSpec`, `generate_report`). |
| `src/madgan/analysis/` | Typed VAL-only Milestone 1 latent-space analysis contracts (`plot_class_examples`, `plot_latent_projection`, `plot_latent_traversals`, `plot_latent_interpolations`, `analyze_class_overlap`). |
| `src/madgan/cli.py` | Unified `madgan` console script (`run`, `sweep`, `eval`, `status`, `finish`, `report`). |
| `scripts/run_study.py` | Thin CLI compatibility wrapper forwarding `--sweep` / `--run` invocations to `madgan.cli`. |

---

## 4. Dataset, Fairness & Checkpointing Notes

- **Dataset classes (`0..9`):** `0: black swan`, `1: malamute`, `2: Siberian husky`, `3: meerkat`, `4: warthog`, `5: hard disc`, `6: jersey`, `7: lifeboat`, `8: book jacket`, `9: gyromitra`.
- **Splits (`SPLIT_SEED = 47`):** `TEST` = 500 official ILSVRC-2012 val images (50/class, never used for tuning or early stopping); `VAL` = 10% stratified from train folders (~1,300); `TRAIN` = remaining 90% (~11,700); `TRAIN 10%` = fixed stratified 10% subset of `TRAIN` (~1,170).
- **Zero TEST Leakage:** Model and hyperparameter selection use **VAL** metrics strictly (`val_mse` for AE, `val_macro_f1` for classifiers/probes). `TEST` access is blocked unless `allow_test=True` is passed during final evaluation.
- **Resumable Object-Graph Checkpoints:** `CheckpointCallback` persists `last.pt`, `best.pt`, `history.csv`, `done.json`, and `checkpoints.csv` (SHA-256) atomically (`temp -> fsync -> os.replace`), including optimizer, scheduler, `EarlyStoppingCallback`, RNG, and `DataLoader` generator states.
- **Fairness Rules:**
  - Frozen probes (`LinearProbe`, `MLPProbe`, wrapped in self-contained `StandardizedProbe`) encode un-augmented splits once and fit normalization strictly on `TRAIN`.
  - Image classifiers (`EncoderClassifier`, `ResNet18Classifier`) share identical augmentation and `max_classifier_steps = 4000` (`eval_every_steps = 100`, `patience = 7`).
  - `ResNet18Classifier` is tagged `is_ceiling = True` and excluded from fair representation comparisons.
  - Pairwise 10%-label verdicts declare a difference significant only when `|mean_A - mean_B| > max(std_A, std_B)` across seeds `[47, 147, 247]`.
