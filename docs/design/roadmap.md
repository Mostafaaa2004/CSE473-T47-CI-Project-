# `madgan` Architectural Upgrade Roadmap (Approach A — Phased Plan)

This document is the authoritative, phase-by-phase engineering plan for upgrading `madgan` from a script-and-config repository into an installable, industry-grade Python ML library (`pyproject.toml` + `src/madgan/`, imported as `import madgan as mg`) modeled on the core backend and frontend design patterns of **PyTorch**, **TensorFlow 2**, **scikit-learn**, and **Keras 3**, while satisfying the engineering, reproducibility, and auditability requirements of `Project Description - Fall 26.pdf`.

---

## 1. Executive Summary & Locked Design Decisions

### Strategy & Scope
- **Approach A (Phased Clean Package):**
  - Introduce `pyproject.toml` and `src/madgan/` as a first-class installable package (`pip install -e . --no-deps`).
  - Configure `[tool.setuptools.packages.find]` with `where = ["src"]` and `include = ["madgan*"]` so temporary legacy folders (`src/models`, `src/engine`, etc.) are never installed as top-level packages.
  - Execute sequentially across **Phases 0–5** (one clean branch/PR per phase). Legacy `src/engine/` stays **frozen untouched** during Phases 0–4 while new `madgan.engine` code is tested by new tests; thin re-export shims are used only for `core`, `data`, and `models` where zero-friction interoperability is cheap, and all legacy `src/*` folders + `src/__init__.py` are retired in Phase 5.
  - **Fresh Checkpoint Format:** No backwards-compatibility reader for pre-refactor `.pt` files is needed; `Checkpointer` uses one clean object-graph schema from day one.
- **Model Scope (TA-Approved):**
  - **Milestone 1 implements `ConvAE` only** (`d=32`, `d=128`, `d=512`, `d=128` denoising) through completion of all Milestone 1 tasks.
  - **`ConvVAE`** is implemented **after Milestone 1 is complete** (Phase 6A), followed by **Milestone 2** (`ConvDiscriminator`, `VAEGAN`, `CustomAdamW`, three scratch classifiers, `FID`/`KID`, synthetic data mixing — Phase 6B). Every core boundary (`BaseAutoencoder`, `LatentOutput`, open registries, `Trainer`, `Checkpointer`, `evaluate`, `Study`, adaptive `report.py`, `EncoderClassifier`) is engineered so both land **purely additively** with zero rewrites to core code.

### Locked Architectural Contracts
- **Facade & Block Purity ([facade.md](file:///mnt/04048B17048B0ABE/Projects/AI/madgan/docs/design/facade.md) & [baseautoencoder.md](file:///mnt/04048B17048B0ABE/Projects/AI/madgan/docs/design/baseautoencoder.md)):**
  - **Pure Building Blocks (`MadGanBlock(nn.Module, SerializableMixin)`):** `ConvDownBlock`, `ConvUpBlock`, `ConvEncoder`, `ConvDecoder`, swappable heads (`GAPHead`, `FlattenHead`, `LatentHead`), and future `ConvDiscriminator` stay pure PyTorch `nn.Module`s with **no `.fit()` or `.evaluate()`**.
  - **Trainable Models (`MadGanModule(nn.Module, SerializableMixin)`):** Complete trainable models (`ConvAE`, `EncoderClassifier`, `ResNet18Classifier`, `LinearProbe`, `MLPProbe`, `StandardizedProbe`, and future `ConvVAE`, `VAEGAN`, M2 scratch classifiers) inherit `MadGanModule`.
  - **Universal Methods on `MadGanModule`:**
    - `.fit(data, *, max_epochs=None, max_steps=None, eval_every_epochs=None, eval_every_steps=None, optimizer=None, loss=None, scheduler=None, callbacks=None, run_dir=None, device="auto", **trainer_kwargs) -> RunResult` — stateless delegation to `Trainer` via a **lazy import** inside `.fit()`.
      - **In-Memory Default:** `model.fit(data)` writes **nothing to disk** (scikit-learn / Keras style) unless `run_dir=` or explicit disk callbacks (`CheckpointCallback`, `RunRecordCallback`) are passed. `mg.run()` / `mg.run_study()` always attach disk persistence under `results/`.
      - **Fit Regime Resolution (`None` Sentinels):**
        1. Only `max_epochs` passed → train by epochs (no `max_steps` cap).
        2. Only `max_steps` passed → train by steps (no `max_epochs` cap).
        3. Both passed → stop at whichever hits first.
        4. Neither passed → fall back to `model.default_fit_config()` (`ConvAE`: `max_epochs=40, eval_every_epochs=1`; `BaseClassifier`: `max_steps=4000, eval_every_steps=100`).
    - `.evaluate(data, split="val", *, allow_test=False, device="auto", **trainer_kwargs) -> dict[str, Any]` — stateless facade to `Trainer.evaluate(...)` sharing the exact same validation/metric contract, with `split="test"` guarded by `allow_test=True`.
    - `.save_checkpoint(path, ...)` and `@classmethod .load_checkpoint(path, map_location="cpu")` — self-describing weights + `get_config()`.
    - `.get_config() -> dict[str, Any]` and `@classmethod .from_config(cls, cfg)` (plus `get_params()`, `set_params()`, `clone()`).
    - `.summary(input_size=None) -> str` and `.num_parameters(trainable_only=False) -> int`.
  - **Trainer Hooks on `MadGanModule`:**
    - `default_fit_config() -> dict[str, Any]`
    - `training_step(batch, state) -> StepOutput`
    - `validation_step(batch, state) -> StepOutput`
    - `configure_optimizers() -> Optimizer | dict[str, Optimizer]` (paired with `manual_optimization: bool = False` for multi-optimizer future `VAEGAN`)
    - `configure_metrics() -> dict[str, Metric]`
  - **Thin Abstract Capability Bases (Option 1 from [baseautoencoder.md](file:///mnt/04048B17048B0ABE/Projects/AI/madgan/docs/design/baseautoencoder.md)):**
    - `BaseAutoencoder(MadGanModule)`: abstract capability base owning **no submodules in `__init__`**; defines `.encode(x) -> LatentOutput`, `.decode(z) -> Tensor`, `.extract_features(x) -> Tensor`, and `forward(x) -> LatentOutput`. `ConvAE` (and future `ConvVAE`) own `self.encoder` and `self.decoder`. Future `VAEGAN(BaseAutoencoder)` owns `self.vae` (sharing its weights directly for joint training) and `self.discriminator`, exposing `.encoder` / `.decoder` via `@property` so `state_dict()` never duplicates keys.
    - `BaseClassifier(MadGanModule)`: defines `.predict(x_or_loader)` and `.predict_proba(x_or_loader)`.
    - `EncoderClassifier(BaseClassifier)`: **deep-copies `encoder` by default (`share_encoder: bool = False`)** so downstream fine-tuning runs never silently mutate a shared `ae.encoder` (`share_encoder=True` available as explicit opt-in). Uses **`freeze_encoder: bool = False`** uniformly across constructor, methods (`.freeze_encoder()` / `.unfreeze_encoder()`), and YAML configs (dropping `freeze_backbone` completely). Freeze semantics:
      - `share_encoder=False` (default, isolated copy): honors `freeze_encoder` unconditionally (`True` → `self.freeze_encoder()`, `False` → `self.unfreeze_encoder()` so copying a previously frozen encoder never silently trains zero backbone weights).
      - `share_encoder=True` (opt-in, live reference): applies `self.freeze_encoder()` when `freeze_encoder=True`, and leaves the caller's existing `requires_grad` state untouched when `freeze_encoder=False` to avoid unexpected in-place side effects on `ae.encoder`.
  - **Explicitly Kept OFF `MadGanModule`:** Multi-run sweeps / 3-seed repeats (`Study`), latent standardization (`LatentScaler` / `StandardizedProbe`), and reporting/FID orchestration (`experiments/report.py`, `metrics/`, `generation/`).
- **Overrides, Packaging Defaults, Cache, Partial Sweeps & Lifecycle Controls ([overrides_finish_patience.md](file:///mnt/04048B17048B0ABE/Projects/AI/madgan/docs/design/overrides_finish_patience.md)):**
  - **Packaged Defaults + Repo-Local Override:** Ship `src/madgan/core/defaults.yaml` via `importlib.resources` (`[tool.setuptools.package-data] madgan = ["core/defaults.yaml"]`) as the fallback, while `load_base_config()` checks: (1) explicit `base_config=` path, (2) `MADGAN_BASE_CONFIG` env var, (3) `Path.cwd() / "configs" / "base.yaml"` (or repo root `configs/base.yaml`), (4) packaged `defaults.yaml`. A Phase 0 sync test guarantees `defaults.yaml == configs/base.yaml`.
  - **Model-Agnostic Overrides & Unbypassable Run-ID Collision Guard:** `load_config(path, overrides=...)`, `mg.run(cfg_or_path, overrides=...)`, `mg.run_study(..., overrides=...)`, and CLI `-o` / `--override key=val` all accept both nested dicts and dotted keys for any model/loss/optimizer/train field. `load_config` records applied overrides in `_applied_overrides` inside the config dict so even `cfg = mg.load_config(path, overrides=...); mg.run(cfg)` triggers the warning + deterministic `<run_id>__ov_<hash8>` suffix whenever `run_id` was not explicitly overridden.
  - **Autoreload-Safe Session Dataset Cache:** `_SESSION_NPZ_CACHE` lives in a dedicated tiny module `src/madgan/data/_cache.py` initialized via `sys.modules.get(__name__)` (`getattr(_mod, "_SESSION_NPZ_CACHE", {})`), keyed by `(resolved_path, size, mtime_ns)`. Survives both normal edits to `dataset.py`/`datamodule.py` AND direct reloads of `_cache.py` under `importlib.reload` and IPython `%autoreload 2`.
  - **Partial Sweeps & Lifecycle Controls:** `mg.run_study(..., only=[...], partial=True)`, `mg.status(results_root=...)`, `mg.finish(run_id, results_root=...)`, plus Colab Cell 1 (`BRANCH` + `pip install -e . --no-deps` + `%autoreload 2`).
- **Adaptive Data-Driven Reporting ([adaptive_model_reporting.md](file:///mnt/04048B17048B0ABE/Projects/AI/madgan/docs/design/adaptive_model_reporting.md)):**
  - **Uniform Flat Metric Keys + TensorBoard Tag Boundary:** Standardize on flat underscore keys everywhere in code, configs, `history.csv`, `results/runs/*.json`, and `report.py` (`train_loss`, `val_loss`, `val_mse`, `val_top1_acc`, `val_macro_f1`, `active_units`, `latent_dim`, and future `val_kl`, `val_neg_elbo_beta1`). Only at the `TensorBoardCallback` visualization boundary are tags formatted with slashes (via optional `tb_tag` on `MetricSpec`, falling back to splitting the leading prefix such as `val_mse` → `val/mse`).
  - `report.py` uses declarative `TableSpec` / `ColumnSpec(key, header, fmt, source, always_show)` with presence-based column pruning + `METRIC_SPECS` (`display_name`, `fmt`, `higher_is_better`, `tb_tag`), reading directly from `results/runs/*.json`. On `ConvAE`-only runs, VAE columns (`beta`, `val_kl`, `val_neg_elbo_beta1`) are automatically omitted; when `ConvVAE` runs land in Phase 6A, those columns appear automatically with zero edits to `report.py`.

---

## 2. Phase Overview

| Phase | Suggested Branch | Scope & Deliverables | Primary Modules | Verification Gate |
|---|---|---|---|---|
| **Phase 0** | `feat/pkg-core-contracts` | Installable `madgan` package (`include = ["madgan*"]`), packaged `defaults.yaml`, typed core dataclasses, zero-side-effect config & dotted/nested overrides with `_applied_overrides` tracking, open registries, serialization/cloning, canonical IO & seeding | `pyproject.toml`, `src/madgan/__init__.py`, `src/madgan/core/*` | `pip install -e . --no-deps`; zero import-time disk I/O test; `defaults.yaml == configs/base.yaml` sync test; override collision guard & `clone()` tests; existing `pytest` green |
| **Phase 1** | `feat/data-module-and-cache` | Split-safe `ImageNet10DataModule` with autoreload-safe `_cache.py` & `allow_test=False` guard, `LatentScaler` + `LatentDataModule`, deduplicated preprocessing | `src/madgan/data/*`, `src/madgan/data/preprocessing/*` | `_cache.py` reload survival test (`importlib.reload` + `superreload` simulation) & `(path, size, mtime_ns)` invalidation; `allow_test` guard test; `LatentScaler` TRAIN-only test; existing data tests green |
| **Phase 2** | `feat/models-facade-metrics` | `MadGanBlock`, `MadGanModule` facade, thin `BaseAutoencoder`/`ConvAE`, `BaseClassifier`/`EncoderClassifier` (deep-copy + `freeze_encoder`)/`ResNet18`/Probes/`StandardizedProbe`, losses, optimizers, stateful `Metric`s + `METRIC_SPECS`, `check_model_contract()` | `src/madgan/{models,losses,optim,metrics}/*`, `configs/m1_cls_{baseline,finetune}.yaml`, `tests/contract.py` | `check_model_contract()` passes on every model; `LatentOutput` non-`None` mapping compat verified; `EncoderClassifier` deep-copy isolation & `StandardizedProbe` portability tests; existing `test_shapes.py` green |
| **Phase 3** | `feat/unified-trainer-callbacks` | Object-graph `Checkpointer` (clean schema), one unified `Trainer` (epoch/step `None`-sentinel resolution, in-memory default, multi-optimizer ready), composable `Callback`s, single-pass `ReconGridArtifactCallback`, wired `MadGanModule.fit()`/`.evaluate()` | `src/madgan/engine/*`, `src/madgan/engine/callbacks/*` | `ae.fit(data)` & `clf.fit(data)` in-memory default test (zero disk writes); interrupt/resume parity (including `EarlyStopping` + `DataLoader` shuffle); `KeyboardInterrupt` `"interrupted"` test; 1-pass recon check; 2-optimizer dummy `manual_optimization` test; frozen legacy `src/engine/` tests remain green |
| **Phase 4** | `feat/experiments-cli-report` | `mg.run` (unbypassable collision guard), `mg.status`, `mg.finish`, in-process `Study` (`only=`, `partial=`), model-agnostic `evaluate`, adaptive data-driven `report.py` (`TableSpec`/`ColumnSpec`, `results/runs/*.json`, `val_macro_f1`), unified `madgan` CLI | `src/madgan/experiments/*`, `src/madgan/cli.py` | ConvAE override (`model.latent_dim`, `train.noise_std`) + `load_config`→`run` collision guard test; `only=`/`partial=True` test; `mg.finish()` end-to-end test; model-agnostic `evaluate` SHA-256 test; adaptive `report.py` column-pruning & `val_macro_f1` selection tests |
| **Phase 5** | `feat/notebooks-docs-cleanup` | Upgraded `notebooks/01_autoencoder.ipynb` (`BRANCH` + `%autoreload 2`), thin `scripts/run_study.py`, `analysis/` contracts on `BaseAutoencoder`, remove temporary `LatentOutput` mapping methods, migrate tests & retire legacy `src/*` shims + `src/__init__.py`, sync `README.md` & `docs/design_decisions.md` | `notebooks/*`, `scripts/*`, `src/madgan/analysis/*`, `tests/*`, `README.md` | Fresh `pip install -e . --no-deps && pytest -q`; notebook AST/import check; `madgan --help` & `scripts/run_study.py --dry-run` pass; `src/` contains only `src/madgan/` |
| **Phase 6** *(Post-M1 Additive)* | `feat/convvae` & `feat/m2-*` | **6A (after M1):** `ConvVAE(BaseAutoencoder)`, `VAELoss`, `KLDivergenceMetric`/`NegELBOBeta1Metric`, `KLWarmupCallback`. **6B (M2):** `ConvDiscriminator`, `VAEGAN(BaseAutoencoder)`, `CustomAdamW`, 3 scratch classifiers, `FIDKIDMetric`/`FIDMonitorCallback`, `StepsToTargetCallback`, `generation/` + `synthetic_ratio` | Additive files only across `models/`, `losses/`, `optim/`, `metrics/`, `engine/callbacks/`, `generation/` | `check_model_contract()` + `VAEGAN` zero duplicate `state_dict` keys + `CustomAdamW` parity + adaptive `report.py` auto-enables VAE/M2 columns with zero edits |

---

## 3. Detailed Phase-by-Phase Breakdown

### Phase 0 — Package Skeleton & Core Contracts

**Goal:** Turn the repository into an installable Python library (`madgan`) with zero import-time side effects, bundled fallback defaults, unified atomic IO, typed state containers, open registries, and unbypassable dotted/nested config overrides.

**Files & Public Contracts:**
- `pyproject.toml`:
  - PEP 621 metadata (`name = "madgan"`, `requires-python = ">=3.9"`, `[project.scripts] madgan = "madgan.cli:main"`).
  - `[tool.setuptools] package-dir = {"" = "src"}`
  - `[tool.setuptools.packages.find] where = ["src"]`, `include = ["madgan*"]` *(explicitly ignores legacy `src/models`, `src/engine`, `src/cli`, etc.)*.
  - `[tool.setuptools.package-data] madgan = ["core/defaults.yaml"]` *(ensures `pip install .` and wheels bundle fallback defaults)*.
- `src/madgan/__init__.py`: Clean curated exports (grown phase-by-phase) + `__version__`.
- `src/madgan/core/defaults.yaml`: Packaged fallback copy of `configs/base.yaml`.
- `src/madgan/core/io.py`: Single canonical `atomic_write_file(target_path, write_fn)` (temp file in target dir + `fsync` + `os.replace`) and `sha256_file(path)`.
- `src/madgan/core/types.py`: Plain `@dataclass` containers:
  - `LatentOutput(z: Tensor, mu: Tensor | None = None, logvar: Tensor | None = None, x_recon: Tensor | None = None)`:
    - During Phases 2–4, implements mapping methods (`__getitem__`, `get`, `__contains__`, `keys`, `items`) exposing **only non-`None` fields** so legacy `src/*` code/tests (`out["x_recon"]`, `"mu" in out`, `set(out.keys()) == {"x_recon", "z"}`) continue passing untouched while new code uses clean attributes (`out.z`, `out.x_recon`). Retired to a plain `@dataclass` in Phase 5.
  - `StepOutput(loss: Tensor, metrics: dict[str, float | Tensor] = ..., artifacts: dict[str, Any] = ...)`
  - `TrainState(epoch, global_step, best_metric, monitor_name, monitor_mode, no_improve_evals, history, total_train_time_sec, peak_gpu_bytes, stop_training, optimizers, schedulers, eval_artifacts)`
  - `RunResult(run_id, status, metrics, history, checkpoint_path, checkpoint_sha256, run_record_path, artifacts_dir, summary)`
- `src/madgan/core/registry.py`: Open decorator `Registry(name)` with `.register(name)` and `.build(name_or_cfg, **kwargs)` for `MODELS`, `HEADS`, `LOSSES`, `OPTIMIZERS`, `SCHEDULERS`, `METRICS`, `CALLBACKS`.
- `src/madgan/core/serialization.py`: `SerializableMixin` (`get_config()`, `@classmethod from_config(cls, cfg)`, `get_params(deep=True)`, `set_params(**params)`, and `clone(obj)` supporting nested `SerializableMixin` components).
- `src/madgan/core/config.py`:
  - **Zero import-time disk I/O:** No module-level `load_base_config()` calls anywhere in `src/madgan/`.
  - `load_base_config(path=None)` resolution precedence: (1) explicit `path`, (2) `os.environ.get("MADGAN_BASE_CONFIG")`, (3) `Path.cwd() / "configs" / "base.yaml"` (or repo-root `configs/base.yaml` when running in-tree), (4) packaged `importlib.resources.files("madgan.core").joinpath("defaults.yaml")`.
  - `apply_overrides(cfg, overrides)`: Normalizes both nested dicts and dotted keys (plus CLI `key=val` strings via `yaml.safe_load`), rejecting conflicting sibling overrides.
  - `load_config(path, overrides=None, validate=True)`: Merges onto base config, applies `overrides`, and stores any applied overrides in `merged["_applied_overrides"]` so downstream `mg.run(cfg)` cannot bypass the run-ID collision guard.
  - `resolve_run_id_with_overrides(cfg, extra_overrides=None)`: Combines `cfg.get("_applied_overrides")` with `extra_overrides`; if non-empty and `"run_id"` was not explicitly overridden, emits `warnings.warn(...)` and deterministically appends `__ov_<sha256_8>`.
  - `validate_config(cfg)`, `get_classes(cfg=None)`, `get_synset_maps(cfg=None)`, `get_paths(project_root=None)`.
- `src/madgan/core/seed.py`: `set_seed`, `get_rng_state`, `set_rng_state`.

**Backwards Compatibility:**
- Thin re-export shims in `src/utils/config.py` and `src/utils/seed.py` forwarding to `madgan.core.*`.

**Exit Criteria:**
- `pip install -e . --no-deps` installs ONLY `madgan` (verified via package discovery check — no top-level `models`/`engine`/`cli` installed).
- Importing `madgan` performs zero disk reads (tested outside repo root and with `open` spy).
- Sync test asserts `defaults.yaml == configs/base.yaml`.
- Unit tests verify dotted + nested `apply_overrides`, unbypassable `_applied_overrides` collision guard (`load_config` → `resolve_run_id_with_overrides`), `SerializableMixin` round-trip/`clone()`, and all existing `pytest` tests stay green.

---

### Phase 1 — Split-Safe Data Layer, Autoreload-Safe Cache & Preprocessing

**Goal:** Eliminate import-time globals in `dataset.py`/`splits.py`, build an autoreload-safe in-RAM dataset cache, introduce a split-safe `ImageNet10DataModule` with Milestone 2 synthetic-mixing hooks, and decouple latent standardization via `LatentScaler`.

**Files & Public Contracts:**
- `src/madgan/data/_cache.py`: Tiny dedicated cache module storing `_SESSION_NPZ_CACHE` via:
  ```python
  import sys
  _mod = sys.modules.get(__name__)
  _SESSION_NPZ_CACHE: dict[tuple[str, int, int], dict] = (
      getattr(_mod, "_SESSION_NPZ_CACHE", {}) if _mod is not None else {}
  )
  ```
  Keyed by `(str(resolved_path), stat.st_size, stat.st_mtime_ns)` with a `clear_session_cache()` helper. Survives edits to `dataset.py`/`datamodule.py` AND direct reloads under both `importlib.reload` and IPython `%autoreload 2` (`superreload`).
- `src/madgan/data/preprocessing/`: Migrate `build_subset.py`, `imagenet_io.py`, `splits.py`, `transforms.py`, `verify_dataset.py` using `madgan.core.io` and explicit defaults (`num_classes: int = 10`, lazy config lookup only when needed).
- `src/madgan/data/dataset.py`: `ImageNet10Dataset`, `uint8_hwc_to_float_chw`, `build_train_augmentation(aug_cfg=None)`, `seed_worker`, `ensure_local_npz`, `load_npz_dataset(path, cache: bool = True)`.
- `src/madgan/data/datamodule.py`: `ImageNet10DataModule`:
  - Public attributes: `archive_path`, `batch_size`, `label_fraction` (`1.0` or `0.1`), `augment_train`, `seed`, `num_workers`, `synthetic_images=None`, `synthetic_labels=None`, `synthetic_ratio=0.0`, `augmentation_cfg=None`.
  - Validates split disjointness (`verify_splits`) on load; uses `load_npz_dataset(..., cache=True)`.
  - Exposes `.train_loader(seed=None)`, `.val_loader()`, `.test_loader(*, allow_test: bool = False)` (raises `PermissionError` unless `allow_test=True`), `.val_class_grid_batch(num_classes=10)`, `.get_config()`.
  - Ready for Milestone 2 (`synthetic_ratio` in `{0.0, 0.25, 0.5, 1.0}` mixing equal-per-class synthetic samples into TRAIN only while keeping VAL/TEST untouched).
- `src/madgan/data/latents.py`:
  - `LatentScaler`: `fit(z_train)` → stores `mean_`, `std_`; `transform(z)`; `state_dict()` / `load_state_dict()`.
  - `LatentDataModule`: wraps cached or freshly extracted un-augmented latent splits (`z_train`, `z_train_10pct`, `z_val`, `z_test`), fits `LatentScaler` **strictly on the active TRAIN split**, and exposes `.train_loader()`, `.val_loader()`, `.test_loader(allow_test=False)`.

**Backwards Compatibility:**
- Thin re-export shims in `src/data/dataset.py` and `src/preprocessing/*.py`.

**Exit Criteria:**
- `_cache.py` test verifies cache hit on identical `(path, size, mtime_ns)`, invalidation on `mtime_ns`/`size` change, AND survival across both `importlib.reload` and simulated IPython `superreload`.
- `ImageNet10DataModule.test_loader()` raises unless `allow_test=True`.
- `LatentScaler` verifies zero VAL/TEST leakage and `state_dict()` round-trip parity.
- Existing `test_dataset.py`, `test_splits.py`, `test_verify_dataset.py` pass unchanged.

---

### Phase 2 — Composable Models, `MadGanModule` Facade, Losses, Optimizers & Stateful Metrics

**Goal:** Implement the `MadGanBlock` / `MadGanModule` hierarchy, thin abstract `BaseAutoencoder`, `ConvAE`, `EncoderClassifier` (deep-copy default + `freeze_encoder`), `StandardizedProbe`, open registries for losses/optimizers, stateful `Metric`s + `METRIC_SPECS`, and `check_model_contract()`.

**Files & Public Contracts:**
- `src/madgan/models/base.py`:
  - `MadGanBlock(nn.Module, SerializableMixin)`: pure structural modules — no `.fit()`, `.evaluate()`, or optimizer hooks.
  - `MadGanModule(nn.Module, SerializableMixin)`:
    - Universal methods: `.fit(...)`, `.evaluate(...)`, `.save_checkpoint(path, extra=None)`, `@classmethod .load_checkpoint(path, map_location="cpu")`, `.get_config()`, `@classmethod .from_config(cfg)`, `.summary(input_size=None)`, `.num_parameters(trainable_only=False)`.
    - Hooks: `default_fit_config()`, `training_step(batch, state)`, `validation_step(batch, state)`, `configure_optimizers()`, `configure_metrics()`, `manual_optimization: bool = False`.
  - `BaseAutoencoder(MadGanModule)`: **thin abstract capability base** owning no submodules in `__init__` ([baseautoencoder.md](file:///mnt/04048B17048B0ABE/Projects/AI/madgan/docs/design/baseautoencoder.md)); defines `.encode(x) -> LatentOutput`, `.decode(z) -> Tensor`, `.extract_features(x) -> Tensor`, `forward(x) -> LatentOutput`, and `default_fit_config() -> {"max_epochs": 40, "eval_every_epochs": 1}`.
  - `BaseClassifier(MadGanModule)`: defines `.predict(x_or_loader, device=None)`, `.predict_proba(x_or_loader, device=None)`, and `default_fit_config() -> {"max_steps": 4000, "eval_every_steps": 100}`.
- `src/madgan/models/blocks.py`: `ConvDownBlock`, `ConvUpBlock`.
- `src/madgan/models/encoder.py` & `decoder.py`: `ConvEncoder(MadGanBlock)`, `ConvDecoder(MadGanBlock)` with public attributes and `get_config()`.
- `src/madgan/models/heads.py`: Swappable `GAPHead`, `FlattenHead`, `LatentHead` registered in `HEADS`.
- `src/madgan/models/autoencoder.py`: `ConvAE(BaseAutoencoder)` owning `self.encoder`, `self.decoder`, `self.fc_z`, returning `LatentOutput(z=..., x_recon=...)`; `add_gaussian_noise`, `count_parameters`.
- `src/madgan/models/classifiers.py`:
  - `EncoderClassifier(BaseClassifier)`:
    - `__init__(encoder, num_classes=10, head_type="gap", head=None, dropout=0.2, latent_dim=None, latent_activation=False, freeze_encoder=False, share_encoder=False)`:
      - Deep-copies `encoder` by default (`share_encoder=False`) so downstream fine-tuning never mutates `ae.encoder`.
      - Performs **zero disk I/O in `__init__`**; exposes `.load_encoder_from(source: BaseAutoencoder | str | Path)` supporting `"encoder.*"`, `"fc_z.*"`, and future `"fc_mu.*"`. (Config builder `MODELS.build(cfg)` handles optional `pretrained_ae_checkpoint` by calling `.load_encoder_from()` *after* instantiation.)
      - Freeze semantics: when `share_encoder=False`, honors `freeze_encoder` unconditionally (`True` → `self.freeze_encoder()`, `False` → `self.unfreeze_encoder()`); when `share_encoder=True`, applies `self.freeze_encoder()` if `freeze_encoder=True` and otherwise leaves `encoder`'s existing `requires_grad` flags untouched.
      - `parameter_groups(base_lr, backbone_lr_scale=1.0)` **omits frozen parameters** (`requires_grad=False`).
  - `ResNet18Classifier(BaseClassifier)`: `stem_mode in {"standard", "small_64"}`, internal `im_mean`/`im_std` persistent buffers, `parameter_groups()`.
- `src/madgan/models/probes.py`: `LinearProbe(BaseClassifier)`, `MLPProbe(BaseClassifier)`, and `StandardizedProbe(BaseClassifier)` storing `mean`/`std` as persistent PyTorch buffers so probe checkpoints are 100% portable without external `.npz` file paths.
- `configs/m1_cls_baseline.yaml` & `configs/m1_cls_finetune.yaml`: Update `freeze_backbone: false` → `freeze_encoder: false`.
- `src/madgan/losses/`: `AELoss`, `CrossEntropyLossWrapper` registered in `LOSSES`.
- `src/madgan/optim/`: `OPTIMIZERS` (`adam`, `adamw`, `sgd`, `rmsprop`, `nadam`) & `SCHEDULERS` (`none`, `cosine`, `step`) registries.
- `src/madgan/metrics/`: Stateful `Metric` ABC (`reset()`, `update(...)`, `compute() -> dict[str, float]`) + `METRIC_SPECS` metadata registry (`MetricSpec(key, display_name, fmt, higher_is_better, tb_tag=None)`):
  - `MeanMetric`, `ReconstructionMSEMetric`, `ActiveUnitsMetric(var_threshold=0.01)`, `ClassificationMetrics(num_classes=10)` (Top-1 acc, macro-F1, confusion matrix), `summarize_repeats()`, `compare_models_by_std_rule()`.
- `tests/contract.py`: `check_model_contract(model, sample_batch)` verifying output contract, finite non-zero gradients, `get_config()`/`from_config()` JSON round-trip, `save_checkpoint()`/`load_checkpoint()` bit-exact eval parity, `summary()`, `num_parameters()`, and `MadGanBlock` purity (no `.fit`/`.evaluate`).

**Backwards Compatibility:**
- Thin re-export shims in `src/models/*`, `src/losses/*`, and `src/utils/metrics.py` (with `LatentOutput` non-`None` mapping methods keeping legacy `src/engine/` & `test_shapes.py` green).

**Exit Criteria:**
- `check_model_contract()` passes on `ConvAE`, `EncoderClassifier` (`gap`/`flatten`/`latent`), `ResNet18Classifier` (`standard`/`small_64`), `LinearProbe`, `MLPProbe`, and `StandardizedProbe`.
- `EncoderClassifier(ae.encoder)` deep-copy test confirms mutating/training the classifier leaves `ae.encoder` weights bit-identical, and `freeze_encoder=False` unfreezes a copy of a frozen encoder.
- `EncoderClassifier(ae.encoder, freeze_encoder=True).parameter_groups(...)` contains zero frozen params.
- `StandardizedProbe` checkpoint evaluates identically after deleting external `.npz` files.
- Existing `test_shapes.py` and `test_configs.py` pass unchanged.

---

### Phase 3 — Unified `Trainer`, Object-Graph `Checkpointer` & Composable `Callback`s

**Goal:** Implement **one** clean `Trainer`, TF-style object-graph `Checkpointer`, and composable `Callback`s; eliminate circular imports and duplicate 10-class recon forward passes; wire `MadGanModule.fit()` / `.evaluate()`. Keep legacy `src/engine/` **frozen untouched** until Phase 5.

**Files & Public Contracts:**
- `src/madgan/engine/checkpoint.py`:
  - `Checkpointer(run_dir, checkpoints_csv=None, results_root=None)` saving/restoring a clean object graph atomically (`temp -> fsync -> os.replace`):
    - `model_state_dict` + `model_config`
    - `optimizers`: `{name: opt.state_dict()}` (1 optimizer or `{"g": ..., "d": ...}`)
    - `schedulers`: `{name: sched.state_dict()}`
    - `callbacks`: `{cb.state_key: cb.state_dict()}` (persists `EarlyStoppingCallback` patience & best score)
    - `train_state`: `epoch`, `global_step`, `best_metric`, `monitor_name`, `monitor_mode`, `history`, `total_train_time_sec`, `peak_gpu_bytes`
    - `rng_state` + `train_loader_generator_state`
  - Handles `check_run_status()`, `mark_run_done()`, `register_checkpoint()` (SHA-256), `append_trial_row()`, `load_completed_trial_ids()`, and device-aware `update_peak_gpu_bytes(prev, device=device)`.
- `src/madgan/engine/callbacks/`:
  - `base.py`: `Callback` ABC (`on_train_begin`, `on_epoch_begin/end`, `on_step_begin/end`, `on_eval_begin/end`, `on_interrupt`, `on_exception`, `on_train_end`, optional `state_dict()` / `load_state_dict()`).
  - `checkpoint.py`: `CheckpointCallback(run_dir, monitor="val_loss", mode="min", min_delta=0.0, checkpoints_csv=..., results_root=..., split_regime="100pct")`.
  - `early_stopping.py`: `EarlyStoppingCallback(monitor="val_loss", mode="min", patience_evals=7, min_delta=1e-4)` (resumable via `state_dict()`, sets `state.stop_training = True`).
  - `run_record.py`: `RunRecordCallback(runs_dir, run_id, task, config, member=None, suite_id=None, split_regime="100pct", study_role=None, is_ceiling=False, selection_metric=None, selection_mode=None)` — writes flat self-describing `results/runs/<run_id>.json` atomically on start/eval/interrupt/fail/finish.
  - `progress.py`: `ProgressCallback(verbose=True)` (`tqdm.auto` bars + ETA for all models).
  - `viz.py`: `ReconGridArtifactCallback(recon_every=5, output_dir=..., figures_dir=...)` (computes 10-class VAL recon grid **once** per interval into `state.eval_artifacts["recon_grid"]` + saves final PNGs/curves), `LiveNotebookCallback`, and `TensorBoardCallback(log_dir, recon_every=5)` (both read `state.eval_artifacts["recon_grid"]` — zero circular imports, zero double forward passes; `TensorBoardCallback` formats flat underscore keys into slash-grouped tags at the visualization boundary via `MetricSpec.tb_tag` or leading-prefix split like `val_mse` → `val/mse`).
- `src/madgan/engine/trainer.py`:
  - `Trainer(max_epochs=None, max_steps=None, eval_every_epochs=None, eval_every_steps=None, optimizer=None, scheduler=None, loss=None, callbacks=None, run_dir=None, device="auto", stop_after_epoch=None, stop_after_steps=None, seed=None)`
  - **One unified loop (~250 lines):**
    - Applies the `None`-sentinel fit-regime resolution rule (falling back to `model.default_fit_config()` when neither `max_epochs` nor `max_steps` is set).
    - Writes **nothing to disk** unless `run_dir=` or disk callbacks are provided.
    - Respects `optimizer=` / `scheduler=` / `loss=` overrides (for M2's 5-optimizer study) or calls `model.configure_optimizers()`.
    - Supports single-optimizer automatic step AND `model.manual_optimization = True` (for future `VAEGAN`).
    - Unified `KeyboardInterrupt` (`on_interrupt` → `"interrupted"`) and `BaseException` (`on_exception` → `"failed"`) handling across **every** task.
    - `Trainer.evaluate(model, data, split="val", *, allow_test=False) -> dict[str, Any]` runs `model.validation_step` + `model.configure_metrics()` + `measure_inference_time()`.
- Wire `MadGanModule.fit()` and `MadGanModule.evaluate()` in `src/madgan/models/base.py` to `Trainer`.

**Backwards Compatibility:**
- Legacy `src/engine/` remains **frozen untouched** during Phases 3–4 (zero shim maintenance burden); new tests exercise `madgan.engine` directly.

**Exit Criteria:**
- `ae.fit(data, max_epochs=2)` and `clf.fit(data, max_steps=4)` write **zero files** when `run_dir=None`, and respect `default_fit_config()` / `None`-sentinel override precedence.
- Epoch-based interrupt/resume parity (identical `DataLoader` shuffle order & `history`) passes.
- Step-based interrupt/resume parity (including `EarlyStoppingCallback` patience state restore & 100% vs 10% step parity) passes.
- `KeyboardInterrupt` marks `status == "interrupted"` for **both** AE and classifier runs.
- `LiveNotebookCallback` + `TensorBoardCallback` run together with **only 1** 10-class forward pass per `recon_every` epoch.
- Multi-optimizer dummy `MadGanModule` (`manual_optimization = True`, 2 optimizers) passes interrupt → resume test.
- All existing legacy `pytest` tests stay green untouched.

---

### Phase 4 — Level-1 Runner, Sweeps, `status()`/`finish()`, Model-Agnostic `evaluate`, & Adaptive `report`

**Goal:** Deliver the Level 1 Python/CLI UX (`mg.run`, `mg.run_study`, `mg.status`, `mg.finish`), in-process cached sweeps, model-agnostic `evaluate`, and adaptive data-driven `report.py` ([adaptive_model_reporting.md](file:///mnt/04048B17048B0ABE/Projects/AI/madgan/docs/design/adaptive_model_reporting.md)).

**Files & Public Contracts:**
- `src/madgan/experiments/runner.py`:
  - `run(cfg_or_path, *, overrides=None, data_root=None, results_root=None, member=None, device="auto", live_plot=True, enable_tensorboard=True, verbose=True) -> RunResult` — applies dotted/nested overrides, enforces the unbypassable run-ID collision guard (honoring `_applied_overrides` from `load_config`), reuses cached `ImageNet10DataModule`, runs `Trainer.fit()` with full disk callbacks.
  - `status(results_root=None) -> list[dict[str, Any]]` (plus formatted summary printer) — scans `results/artifacts/*` and `results/runs/*.json`.
  - `finish(run_id, *, results_root=None, data_root=None, device="auto") -> RunResult` — fails clearly if no `last.pt`/`best.pt` exists yet; otherwise loads `best.pt` (fallback `last.pt`), reads stored `monitor_name`/`monitor_mode`, runs final VAL eval + `measure_inference_time()`, saves final figures, upserts `checkpoints.csv` SHA-256, writes `done.json`, and marks `results/runs/<run_id>.json` `"completed"`.
- `src/madgan/experiments/study.py`:
  - `run_study(sweep_or_path, *, overrides=None, only=None, partial=False, data_root=None, results_root=None, ae_checkpoint=None, member=None, device="auto", live_plot=True, enable_tensorboard=True) -> dict[str, Any]`
  - Executes all (or `only=`-filtered) runs **in-process** sharing `_SESSION_NPZ_CACHE` and a persistent `LiveNotebookCallback` overlay across runs.
  - Supports **arbitrary dotted/nested trial overrides** via `clone()` + `apply_overrides` (no hardcoded trial-key whitelist) and `enforce_trial_cap: bool = True` (set `False` for M2's 5-optimizer study).
  - `summarize_sweep(..., partial=False)` summarizes completed runs safely when `partial=True`.
  - Manages `LatentDataModule` extraction + `StandardizedProbe` + 10%-label 3-seed repeats cleanly, tagging each `results/runs/<run_id>.json` with `suite_id`, `split_regime`, `study_role`, and `is_ceiling`.
- `src/madgan/experiments/evaluate.py`:
  - `evaluate_checkpoint(checkpoint, split="val", *, verify_sha256=False, save_cm=False, update_run_record=False, data_root=None, results_root=None, device="auto") -> dict[str, Any]`:
  - Resolves path or `checkpoint_id` via `checkpoints.csv`, verifies SHA-256 when requested, reconstructs ANY registered model via `MadGanModule.load_checkpoint()`, constructs the matching data loader (`allow_test=(split == "test")`), and calls `Trainer.evaluate()` — **zero `isinstance` branching**.
- `src/madgan/experiments/report.py` (**Adaptive Data-Driven Design** per [adaptive_model_reporting.md](file:///mnt/04048B17048B0ABE/Projects/AI/madgan/docs/design/adaptive_model_reporting.md)):
  - Reads flat, self-describing run records directly from `results/runs/*.json` (Brief p. 7).
  - Declarative `ColumnSpec(key, header, fmt=".4f", source="val_metrics", always_show=False)` and `TableSpec` with **presence-based column pruning** (drops optional columns missing across all loaded runs; renders `"—"` for partial mixtures).
  - Reads `METRIC_SPECS` for formatting & `higher_is_better` direction, and `selection_metric` from run/sweep records (defaulting to `val_macro_f1` for classifiers, `val_mse` for AE, and `val_neg_elbo_beta1` for future VAE) — **never selects winners on TEST**.
  - Generates Milestone 1 Tables 1.1–1.4 CSVs + Markdown report + pairwise `|mean_a - mean_b| > max(std_a, std_b)` verdicts + best fair model TEST confusion matrix (`.txt` + `.png`).
- `src/madgan/cli.py`: Unified CLI `madgan run | sweep | eval | status | finish | report` supporting repeated `-o key=val` overrides.

**Exit Criteria:**
- Override tests using ConvAE keys (`model.latent_dim=64`, `train.noise_std=0.1`) pass in both `mg.run(path, overrides=...)` and `mg.run(mg.load_config(path, overrides=...))`, triggering the collision guard without touching canonical `done.json`.
- `mg.run_study(..., only=["m1_ae_d128"], partial=True)` succeeds when only 1 of 4 runs is finished.
- `mg.finish(run_id)` finalizes an epoch-2 interrupted AE run cleanly and raises cleanly when no checkpoint exists.
- `evaluate_checkpoint` reproduces exact VAL metrics & catches 1-byte SHA-256 tampering with zero `isinstance` chains.
- `report.py` tests prove: (1) on ConvAE runs, Table 1.2 omits VAE-only columns (`beta`, `val_kl`, `val_neg_elbo_beta1`) automatically; (2) when mock VAE run JSONs include those keys, Table 1.2 displays them with zero changes to `report.py`; (3) best fair classifier is chosen strictly by `val_macro_f1` even when another model has higher `test_top1_acc`.

---

### Phase 5 — Notebooks, Docs, Analysis Contracts & Legacy Cleanup

**Goal:** Switch notebooks, scripts, tests, and documentation onto `import madgan as mg`, remove temporary `LatentOutput` dict shims, retire legacy `src/*` folders + `src/__init__.py`, and lock in clean `analysis/` contracts for Milestone 1 latent analysis.

**Files & Tasks:**
- `notebooks/01_autoencoder.ipynb`:
  - Cell 1: `BRANCH = "main"` selector, `git clone` / `git fetch && git checkout $BRANCH && git pull`, `pip install -q -e $REPO_DIR --no-deps`, and `%load_ext autoreload` + `%autoreload 2`.
  - Remaining cells: clean `import madgan as mg` workflow (`mg.ImageNet10DataModule`, `mg.run_study(..., only=..., partial=...)`, `mg.status()`, `mg.finish()`).
- `scripts/run_study.py`: Thin wrapper forwarding to `madgan.cli` / `madgan.experiments.study`.
- `src/madgan/analysis/latent_analysis.py`: Typed contracts (`plot_class_examples`, `plot_latent_projection`, `plot_latent_traversals`, `plot_latent_interpolations`, `analyze_class_overlap`) operating against `BaseAutoencoder` + `ImageNet10DataModule`.
- `src/madgan/core/types.py`: Remove temporary mapping methods (`__getitem__`, `get`, `__contains__`, `keys`, `items`) from `LatentOutput` so it is a pure plain `@dataclass`.
- `tests/` & `src/`: Migrate all tests cleanly to `madgan.*`; delete frozen legacy `src/{analysis,cli,data,engine,losses,models,preprocessing,utils}` and `src/__init__.py` so `src/` is a pure PEP 517 `src/madgan/` layout.
- `README.md` & `docs/design_decisions.md`: Sync installation (`pip install -e .`), file structure, CLI (`madgan ...`), and Levels 1–3 API examples.

**Exit Criteria:**
- `pip install -e . --no-deps && pytest -q` passes 100% cleanly on a fresh environment.
- `src/` contains only `src/madgan/`.
- Notebook AST/import test validates every `madgan` symbol used in `notebooks/01_autoencoder.ipynb`.
- `scripts/run_study.py --sweep configs/sweeps/m1_ae_sweep.yaml --dry-run` and `madgan --help` pass.

---

### Phase 6 *(Post-Milestone 1 — Purely Additive, Zero Core Rewrites)*

#### Phase 6A — Expand AE to `ConvVAE` (After Milestone 1 Tasks Are Done)
- `ConvVAE(BaseAutoencoder)` in `src/madgan/models/autoencoder.py` (uses `ConvEncoder`, `ConvDecoder`, `fc_mu`, `fc_logvar`, reparameterization trick, `.encode(x) -> LatentOutput(z, mu, logvar)`, `.extract_features(x) -> mu`, `.sample(n)`).
- `VAELoss` in `LOSSES`, `KLDivergenceMetric` & `NegELBOBeta1Metric` in `METRICS` + `METRIC_SPECS`, `KLWarmupCallback` in `engine/callbacks/`, and 6 VAE YAML configs.
- `Trainer`, `Checkpointer`, `evaluate`, `Study`, `EncoderClassifier`, `latent_analysis`, and adaptive `report.py` work immediately with **0 lines changed**.

#### Phase 6B — Milestone 2 Extensions
- `ConvDiscriminator(MadGanBlock)` + `VAEGAN(BaseAutoencoder)` (`self.vae` shared directly + `self.discriminator`, `@property encoder`/`decoder`, `manual_optimization = True`, `configure_optimizers() -> {"g": opt_g, "d": opt_d}`).
- `CustomAdamW(torch.optim.Optimizer)` registered in `OPTIMIZERS` + parity test against `torch.optim.AdamW`.
- Three scratch classifiers (`ResNetVariant`, `EfficientNetVariant`, `SmallViT64`) inheriting `BaseClassifier` and validated by `check_model_contract()`.
- `FIDKIDMetric` + `FIDMonitorCallback` ($\ge 2{,}048$-sample FID during training) + `StepsToTargetCallback` (steps to 90% best VAL accuracy for the 5-optimizer study).
- `src/madgan/generation/` (prior + class-conditional sampling + classifier agreement) feeding `ImageNet10DataModule(..., synthetic_images=..., synthetic_ratio=...)`.

---

## 4. Progressive Disclosure Quick Reference (`madgan` Target UX)

```python
import madgan as mg

# Level 1 — Declarative config / sweeps with model-agnostic overrides & partial runs
res = mg.run(
    "configs/m1_ae_d128.yaml",
    overrides={"model.latent_dim": 64, "train.noise_std": 0.1, "train.epochs": 5},
    member="mohammed",
)
rep = mg.run_study("configs/sweeps/m1_ae_sweep.yaml", only=["m1_ae_d128"], partial=True)
mg.status()                  # inspect running / interrupted / completed runs
mg.finish("m1_ae_d128")      # cleanly finalize an interrupted or plateaued run

# Level 2 — Composable Python & in-memory Facade .fit() / .evaluate()
data = mg.ImageNet10DataModule("data/imagenet10_64x64.npz", batch_size=128, seed=47)
ae = mg.ConvAE(
    encoder=mg.ConvEncoder(channels=(32, 64, 128, 256)),
    decoder=mg.ConvDecoder(latent_dim=128, channels=(256, 128, 64, 32)),
)
print(ae.summary())
run = ae.fit(data)           # uses ConvAE default (40 epochs), in-memory only
val_metrics = ae.evaluate(data, split="val")

# Seamless reuse for classification (deep-copies ae.encoder by default; zero disk I/O in __init__)
clf = mg.EncoderClassifier(ae.encoder, head=mg.GAPHead(256, 10), freeze_encoder=False)
clf.fit(data)                # uses BaseClassifier default (4000 steps, eval every 100)

# Level 3 — Low-level custom training_step / custom Callback (e.g., future VAEGAN)
class CustomAE(mg.ConvAE):
    def training_step(self, batch, state):
        ...
```
