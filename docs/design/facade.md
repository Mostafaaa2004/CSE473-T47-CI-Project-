Why not vae.fit(data)?

Is this possible:

Short answer: **`vae.fit(data)` is great ergonomics**, and you *can* support it—the reason `trainer.fit(vae, data)` is usually preferred in PyTorch-based libraries (like PyTorch Lightning or HuggingFace) comes down to **keeping `nn.Module` pure** and **handling composition**.

Here is the trade-off between the two:

### 1. Why `trainer.fit(vae, data)` is cleaner architecturally
- **Composition stays lightweight:** In `madgan`, `vae.encoder` gets snapped into `EncoderClassifier(vae.encoder, ...)`, and `vae` gets snapped into `VAEGAN(vae, discriminator)`. If `fit()`, `compile()`, device placement, and callback state live on the model (the Keras style), then every model carries training-engine baggage even when it is just acting as a sub-component inside another model.
- **Math vs. infrastructure stay separate:** `vae` defines *what the model is* (`latent_dim`, `beta`, `forward()`, `encode()`, `decode()`). `Trainer` defines *how a run is executed* (`max_steps=4000`, `device="cuda"`, `CheckpointCallback`, `EarlyStopping`, `RunRecordCallback`). The same `vae` instance can be run in a 2-epoch CPU smoke test and a 40-epoch Colab T4 sweep without mutating the model's configuration.
- **Multi-model / adversarial loops (Milestone 2):** A `VAEGAN` coordinates `encoder`, `decoder`, `discriminator`, and two optimizers (`opt_g`, `opt_d`). A `Trainer` naturally orchestrates multi-network training steps without turning `nn.Module` into a God object.
- **Zero PyTorch lock-in:** Because `vae` remains a plain `nn.Module`, any teammate can still drop it into a raw `for x, y in loader:` PyTorch loop with zero surprises.

### 2. Why `vae.fit(data)` is still appealing (the Keras / scikit-learn intuition)
For the 80% case—especially in notebooks—writing:
```python
vae.fit(data, max_epochs=40, callbacks=[...])
```
is shorter and matches scikit-learn and Keras directly, without forcing the user to instantiate a separate `Trainer` object just to run one model.

### 3. You don't actually have to choose — you can have both
If `Trainer` owns the actual execution engine, a base `MadGanModule(nn.Module)` can expose `.fit()` as a **3-line syntactic-sugar wrapper**:

```python
class MadGanModule(nn.Module):
    def fit(self, data, **trainer_kwargs) -> RunResult:
        return Trainer(**trainer_kwargs).fit(self, data)
```

That gives you:
- **Keras/sklearn ergonomics when you want them:** `vae.fit(data, max_epochs=40)`
- **Reusable `Trainer` when you want it:** `trainer = Trainer(...); trainer.fit(vae, data); trainer.fit(probe, data)`
- **Zero duplication:** One training engine under the hood, and `vae` never stores `Trainer` state.

Yes—not only is it possible, it is a textbook **Facade / Delegation** pattern and works cleanly in PyTorch. `vae` stays a pure `nn.Module` with zero stored trainer state, and `.fit()` is just a stateless shortcut.

To make it rock-solid in `madgan` without introducing subtle bugs, handle these four details:

### 1. Avoid Circular Imports

If `MadGanModule` is in `models/base.py` and `Trainer` is in `engine/trainer.py`, importing `Trainer` at the top of `base.py` will trigger a circular import if `trainer.py` imports `MadGanModule` for type hints.

* **Fix:** Do a lazy import of `Trainer` inside `.fit()`.

### 2. Only Inherit It on *Trainable* Models

If `ConvEncoder` and `ConvDecoder` inherit from `MadGanModule`, calling `vae.encoder.fit(data)` would exist in autocomplete even though an encoder has no loss function on its own.

* **Fix:** Keep building blocks (`ConvEncoder`, `ConvDecoder`, `Discriminator`) as plain `nn.Module`. Only full models (`VAE`, `VAEGAN`, `EncoderClassifier`, `ResNetClassifier`) inherit from `MadGanModule`.

### 3. Don't Hide Everything Behind `**trainer_kwargs`

If `.fit(self, data, **trainer_kwargs)` only uses `**kwargs`, VS Code loses autocomplete, type checking, and hover docs for your most common arguments.

* **Fix:** Surface the core arguments explicitly (matching your step-based protocol) and forward the rest via `**trainer_kwargs`.

### 4. Add a `configure_optimizers()` Hook

For `vae.fit(data)` to work without forcing the user to build optimizers manually—while still supporting two optimizers for `VAEGAN` and clean optimizer swapping for the Milestone 2 optimizer study—let the model define its default optimizer(s), and let `Trainer` override them when passed.

---

### Clean Implementation Pattern

```python
from __future__ import annotations
from typing import TYPE_CHECKING, Any
import torch.nn as nn

if TYPE_CHECKING:
    from madgan.engine.trainer import RunResult, Trainer


class MadGanModule(nn.Module):
    """Base class for complete trainable models (VAE, VAEGAN, Classifiers)."""

    def training_step(self, batch: Any, step: int) -> dict[str, Any]:
        raise NotImplementedError

    def validation_step(self, batch: Any) -> dict[str, Any]:
        raise NotImplementedError

    def configure_optimizers(self) -> Any:
        raise NotImplementedError

    def fit(
        self,
        data: Any,
        *,
        max_steps: int = 4000,
        eval_every_steps: int = 100,
        callbacks: list[Any] | None = None,
        device: str = "auto",
        **trainer_kwargs: Any,
    ) -> RunResult:
        from madgan.engine.trainer import Trainer  # lazy import avoids cycles

        trainer = Trainer(
            max_steps=max_steps,
            eval_every_steps=eval_every_steps,
            callbacks=callbacks,
            device=device,
            **trainer_kwargs,
        )
        return trainer.fit(self, data)

```

With this setup, `vae.fit(data, max_steps=4000)` works cleanly in Colab notebooks, `Trainer(...).fit(model, data)` works for multi-run sweeps, and `vae.encoder` stays a lightweight, pure PyTorch `nn.Module`.

### **3 Subtle Edge Cases to Tighten in `facade.md`**

If you adopt this pattern for `madgan`, there are three small details worth pinning down so Milestone 1 & 2 stay frictionless:

1. **Make `Trainer` optimizer override first-class (for M2's 5-Optimizer Study):** `facade.md` mentions letting `Trainer` override `configure_optimizers()` in point 4, but `MadGanModule.fit()` doesn't yet expose `optimizer=` or `loss=` overrides. In Milestone 2, you have to retrain the **exact same classifier** across 5 optimizers × 7 runs. Making `Trainer(..., optimizer=...)` (or `model.fit(data, optimizer=...)`) override `configure_optimizers()` cleanly avoids subclassing a classifier just to swap `AdamW` for `NAdam`.
2. **Add `.evaluate(data, ...)` alongside `.fit()` (and `validation_step` / `test_step` parity):** To fulfill the Uniform Interface pattern (`fit`, `evaluate`, `save_checkpoint`) and Milestone 1/2's strict `VAL` vs. one-shot `TEST` evaluation, `MadGanModule` should also delegate `model.evaluate(data, split="val")` to `Trainer.evaluate(self, data, split=split)` using the same `validation_step` / `Metric` contract.
3. **`training_step` signature for multi-optimizer `VAEGAN`:** In facade.md, `training_step(self, batch: Any, step: int)` assumes automatic backward/step inside `Trainer`. That works great for `ConvVAE` and classifiers, but for `VAEGAN` (which alternates updates between `opt_g` and `opt_d`), either:
    - Pass `optimizers` / `manual_optimization=True` (like Lightning) when `configure_optimizers()` returns a dict `{"g": opt_g, "d": opt_d}`, **or**
    - Have `VAEGAN` return separate generator/discriminator losses or implement `training_step(self, batch, state)` with access to `state.optimizers` and `state.schedulers`.

### **Verdict**

`facade.md` fits `madgan` very well — it gives you Keras/sklearn ergonomics for 80% of usage, keeps sub-networks pure `nn.Module`s, and still leaves `Trainer` in full control of Milestone 2 sweeps and adversarial loops once those 3 small hooks are included.

To keep `MadGanModule` clean without turning it into a God class, split the methods into **universal lifecycle/inspection methods** (on `MadGanModule` itself) and **capability-specific methods** (only on generative or classifier subclasses).

---

### 1. Universal Methods on `MadGanModule` (All Trainable Models)
Every trainable model (`ConvVAE`, `VAEGAN`, `EncoderClassifier`, `ResNet18`, `LinearProbe`, `MLPProbe`, M2 scratch classifiers) benefits from:

- **`.fit(data, ...)`** — Stateless facade to `Trainer(...).fit(self, data)`.
- **`.evaluate(data, split="val", ...)`** — Stateless facade to `Trainer(...).evaluate(self, data, split=split)` using the exact same `validation_step` / `Metric`s (with `split="test"` guarded unless explicitly requested, matching the M1/M2 zero-TEST-leakage rule).
- **`.save_checkpoint(path, ...)` / `@classmethod .load_checkpoint(path, map_location=...)`** — Saves/restores weights **plus** `get_config()` so anyone (or `madgan eval`) can reload a checkpoint into a working model in one line without needing an external YAML file.
- **`.get_config()` / `@classmethod .from_config(cfg)`** *(Keras pattern)* — Pure JSON-serializable hyperparameter dict + reconstruction; enables `clone()` for sweeps/3-seed repeats and self-describing checkpoints.
- **`.summary()`** *(Keras pattern)* — Prints/returns layer output shapes, total/trainable parameter counts, and frozen vs. trainable submodules (directly feeding the M1/M2 report's *Network architectures* & *Table 2.6 Cost* requirements).
- **`.num_parameters(trainable_only=False)`** — Small helper used by `RunRecordCallback` and report tables.

*(Note: `training_step`, `validation_step`, and `configure_optimizers` are the internal **hooks** subclasses implement for `Trainer`.)*

---

### 2. Capability-Specific Methods (Not on `MadGanModule`)
Put these on role-specific base classes or mixins so a classifier never exposes `.decode()` and a VAE never exposes `.predict_proba()`:

| Model Family | Methods | Why Needed (Brief / Design) |
|---|---|---|
| **Generative / Latent** (`ConvVAE`, `ConvAE`, `VAEGAN`) | `.encode(x) -> LatentOutput(mu, logvar, z)` | M1 frozen probes, latent t-SNE/UMAP, traversals, interpolations, active-unit variance. |
| | `.decode(z) -> Tensor` | M1 latent traversals & interpolations; M2 decoder generation. |
| | `.sample(num_samples, class_label=None, device=...) -> Tensor` | M2 prior sampling (64-grid, 10k FID/KID) & class-conditional generation. |
| | `.extract_features(x) -> Tensor` | Deterministic representation (`mu` for VAE, `z` for AE) used by `LatentDataModule`. |
| **Classifiers / Probes** (`EncoderClassifier`, `ResNet18`, `LinearProbe`, `MLPProbe`, M2 nets) | `.predict(x_or_loader) -> Tensor / ndarray` | Clean inference returning class IDs (for M2 classifier agreement & confusion matrices). |
| | `.predict_proba(x_or_loader) -> Tensor / ndarray` | Softmax probabilities without repeating `torch.no_grad()` + `eval()` boilerplate. |
| **Transfer / Fine-Tuning** (`EncoderClassifier`) | `.freeze_encoder()` / `.unfreeze_encoder()` | Already in your codebase; keeps linear-probe vs. fine-tuning swaps explicit. |

---

### 3. What to Keep **Off** `MadGanModule`
- **Multi-run sweeps / 3-seed repeats** → belong in `Study` / `run_study()` (uses `clone(model)`).
- **Latent normalization (`mean_`, `std_`)** → belongs in `LatentScaler` (or a `StandardizedProbe` wrapper).
- **Report tables / FID-KID batch orchestration** → belong in `experiments/report.py` and `generation/` / `metrics/`.