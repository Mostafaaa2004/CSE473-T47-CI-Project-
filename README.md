# madgan

![madgan](docs/madgan.jpeg)

`madgan` is the backend library and Python API for the CSE473 Computational Intelligence course project (Team T47, Ain Shams University). It provides the data pipeline, models, training engine, metrics, and analysis helpers for representation learning on a 10-class ImageNet subset: convolutional autoencoders and VAEs, latent-space analysis, and downstream linear, MLP, and fine-tuned classifiers under full- and low-label regimes.

The project is designed to be driven from notebooks. There is no separate frontend or fixed `train.py`; the intended workflow is to open a Colab or Kaggle notebook, install the package, and call the library through `import madgan as mg`. The small `madgan` CLI mirrors the Python API for local batch jobs and automation.

## Repository layout

| Path | Contents |
| --- | --- |
| `notebooks/` | Primary entry points: data preparation and experiment walkthroughs |
| `src/madgan/` | Backend library: data, models, losses, metrics, trainer, experiments, analysis, and CLI |
| `configs/` | `base.yaml`, experiment configs, and sweep definitions consumed by the API |
| `docs/api/` | Per-module API reference |
| `docs/design/` | Design decisions and architecture roadmap |
| `tests/` | Unit and contract tests |
| `scripts/` | Compatibility wrappers |
| `data/`, `results/` | Local artifacts; large files are not tracked |

## Requirements

- Python 3.9+
- PyTorch 2.0+ (CUDA is recommended for training; CPU is sufficient for tests and smoke checks)
- Remaining dependencies are declared in `pyproject.toml`

## Installation

### Colab and Kaggle (recommended)

Colab and Kaggle already provide PyTorch and the scientific Python stack. Clone the repository into the notebook runtime and install it in editable mode:

```python
import importlib
import os
import subprocess
import sys

REPO_URL = "https://github.com/Mostafaaa2004/CSE473-T47-CI-Project-.git"
REPO_DIR = "/content/ci_project"  # "/kaggle/working/repo" on Kaggle

if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
    subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=True)

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-e", REPO_DIR, "--no-deps"],
    check=True,
)
sys.path.insert(0, os.path.join(REPO_DIR, "src"))
importlib.invalidate_caches()

%load_ext autoreload
%autoreload 2
import madgan as mg
```

`--no-deps` keeps the notebook's preinstalled environment intact. If a dependency is missing, install it explicitly or use the local setup below.

### Local development (optional)

Use this when running tests or developing the backend outside a notebook:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Run the preprocessing smoke test from either environment:

```bash
python -m madgan.data.preprocessing --smoke-test
```

## Data

Prepared data is not committed. The dataset lives outside the repository, typically in Google Drive for Colab or under `/kaggle/working` for Kaggle. Run [notebooks/00_data_fetching_and_preprocessing.ipynb](notebooks/00_data_fetching_and_preprocessing.ipynb) on Kaggle to build `data/imagenet10_64x64.npz` and its split and metadata files from the ILSVRC-2012 localization challenge, or download the prepared `data/` folder from the [shared Drive](https://drive.google.com/drive/folders/1jifb2dXVqpJI1cEsbHBz9zzgqOFl7ReM).

Point the library at the root containing `data/` and `results/`, then load the archive through the data module:

```python
DRIVE_ROOT = "/content/drive/MyDrive/CSE473_T47_CI_Project"
os.environ["CI_PROJECT_ROOT"] = DRIVE_ROOT

paths = mg.get_paths(DRIVE_ROOT)
data = mg.ImageNet10DataModule(
    mg.ensure_local_npz(paths["npz_path"]),
    batch_size=128,
    seed=47,
)
```

On Kaggle, set `CI_PROJECT_ROOT` to the directory containing `data/` and `results/` instead. See [notebooks/README.md](notebooks/README.md) for launch links and [docs/api/data.md](docs/api/data.md) for the data contracts.

## Quick start

After the setup and data cells above, compose and train a model directly in the notebook:

```python
ae = mg.ConvAE(
    encoder=mg.ConvEncoder(channels=(32, 64, 128, 256)),
    decoder=mg.ConvDecoder(latent_dim=128, channels=(256, 128, 64, 32)),
)

# In-memory fit: no artifacts are written unless run_dir= is passed.
run = ae.fit(data, max_epochs=5)
metrics = ae.evaluate(data, split="val")
```

For reproducible, resumable experiments, drive the YAML configs through the same API:

```python
res = mg.run(
    "configs/m1_ae_d128.yaml",
    data_root=DRIVE_ROOT,
    member="your-name",
)
mg.status(data_root=DRIVE_ROOT)
```

`mg.run` writes checkpoints, metrics, and history under `results/artifacts/<run_id>/`. Use `mg.run_study(...)` for a sweep and `mg.generate_report(...)` for comparison tables. The `madgan` CLI exposes the same operations when working in a terminal.

For a complete notebook walkthrough, see [notebooks/01_autoencoder.ipynb](notebooks/01_autoencoder.ipynb).

## Configuration

The configuration layer is part of the backend and is consumed by the notebook API. Notebooks pass config paths to `mg.run` and `mg.run_study`; inspect the merged config before launching:

```python
cfg = mg.load_config(
    "configs/m1_ae_d128.yaml",
    overrides={"model.latent_dim": 64, "train.epochs": 20},
)
cfg["model"]
```

`configs/base.yaml` holds project-wide constants: class list, image size, split fractions, augmentation, and evaluation protocol. Experiment files inherit and override those values. Overrides can be nested dicts or dotted keys.

When launching from a notebook, pass `data_root` and `results_root` so artifacts go to Drive or the Kaggle working directory:

```python
res = mg.run(
    "configs/m1_ae_d128.yaml",
    overrides={"run_id": "m1_ae_d128_notebook", "train.epochs": 5},
    data_root=DRIVE_ROOT,
)
```

Useful environment variables:

- `CI_PROJECT_ROOT` — root containing `data/` and `results/` (used for Colab Drive or Kaggle working directories).
- `MADGAN_BASE_CONFIG` — alternate `base.yaml` when running outside the repository.

Config schemas, environment details, and the optional CLI are documented in [docs/api/cli_and_configs.md](docs/api/cli_and_configs.md). Design rationale is in [docs/design/design_decisions.md](docs/design/design_decisions.md).

## Evaluation protocol

Splits are deterministic (`split_seed: 47` in `configs/base.yaml`).

- `TRAIN`: remaining 90% of the training images after the VAL holdout.
- `VAL`: 10% stratified holdout used for model selection and early stopping.
- `TEST`: 500 held-out images from the official validation set (50 per class), reserved for final reporting and blocked by the data API unless `allow_test=True` is passed.
- `TRAIN 10%`: fixed stratified subset of `TRAIN` for the low-label regime.

Metrics and checkpoint behavior are documented in [docs/api/engine.md](docs/api/engine.md) and [docs/api/experiments.md](docs/api/experiments.md).

## Documentation

- [API reference](docs/api/README.md)
- [Design notes](docs/design/design_decisions.md)
- [Architecture roadmap](docs/design/roadmap.md)
- [Notebooks](notebooks/README.md)

## Contributing

Contributions are welcome through focused pull requests. See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch, test, commit, and review workflow. In short:

1. Open an issue for non-trivial changes.
2. Branch from `main` as `feat/...`, `fix/...`, or `docs/...`.
3. Add or update tests and run `pytest -q`.
4. Open a PR with the motivation, scope, and test evidence; keep it small and request review.

Do not commit datasets, checkpoints, or generated results. They belong in the shared Drive or local `data/` and `results/` directories.
