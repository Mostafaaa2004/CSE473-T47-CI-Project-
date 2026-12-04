# `madgan.models` — Composable Blocks, Models, Heads, Probes & Registry

**Imports:**
- Package import: `from madgan.models import ...`
- Top-level re-exports: all 23 symbols in `madgan.models.__all__` are also re-exported directly on `import madgan as mg`.

`madgan.models` cleanly separates **pure PyTorch building blocks (`MadGanBlock`)** from **trainable models (`MadGanModule`)** that carry `.fit()`, `.evaluate()`, `.summary()`, and self-describing `.save_checkpoint()` / `.load_checkpoint()`.

---

## Architecture Hierarchy

```mermaid
classDiagram
    class nn_Module["torch.nn.Module"]
    class SerializableMixin
    class MadGanBlock
    class MadGanModule {
        +manual_optimization: bool
        +input_modality: str
        +fit(data, ...)
        +evaluate(data, split='val')
        +summary(input_size=None)
        +save_checkpoint(path)
        +load_checkpoint(path)
    }
    class BaseAutoencoder {
        +encode(x) LatentOutput
        +decode(z) Tensor
        +extract_features(x) Tensor
        +preview_reconstructions(data)
    }
    class BaseClassifier {
        +predict_proba(x_or_loader) Tensor
        +predict(x_or_loader) Tensor
    }

    nn_Module <|-- MadGanBlock
    SerializableMixin <|-- MadGanBlock
    nn_Module <|-- MadGanModule
    SerializableMixin <|-- MadGanModule

    MadGanBlock <|-- ConvEncoder
    MadGanBlock <|-- ConvDecoder
    MadGanBlock <|-- GAPHead
    MadGanBlock <|-- FlattenHead
    MadGanBlock <|-- LatentHead

    MadGanModule <|-- BaseAutoencoder
    MadGanModule <|-- BaseClassifier
    BaseAutoencoder <|-- ConvAE
    BaseAutoencoder <|-- ConvVAE
    BaseClassifier <|-- EncoderClassifier
    BaseClassifier <|-- ResNet18Classifier
    BaseClassifier <|-- LinearProbe
    BaseClassifier <|-- MLPProbe
    BaseClassifier <|-- StandardizedProbe
```

---

## Base Classes & Capabilities

### `MadGanBlock`

```python
class MadGanBlock(nn.Module, SerializableMixin)
```

Pure structural `nn.Module` building block with Keras-style `get_config()` / `from_config()` and scikit-learn `get_params()` / `set_params()`. Does **not** expose `.fit()` or `.evaluate()` (use `MadGanModule` for complete trainable models).

---

### `MadGanModule`

```python
class MadGanModule(nn.Module, SerializableMixin)
```

Base class for all complete trainable architectures. Delegates execution to the stateless [`Trainer`](engine.md#trainer) engine while preserving plain `nn.Module` compatibility (`forward`, `state_dict`, `to`).

**Class Attributes**
- **manual_optimization** (`bool`, default=`False`): Set `True` on adversarial/multi-optimizer models (e.g., future `VAEGAN`) whose `training_step` manages optimizer `.step()` / `.zero_grad()` directly.
- **input_modality** (`str`, default=`"image"`): `"image"` for raw-pixel models (`ConvAE`, `EncoderClassifier`, `ResNet18Classifier`) or `"latent"` for frozen-feature probes (`LinearProbe`, `MLPProbe`, `StandardizedProbe`). Used by `evaluate_checkpoint()` to resolve the right DataModule without `isinstance` checks.

**Methods**
- `num_parameters(trainable_only: bool = False) -> int`: Count total or `requires_grad=True` parameters.
- `summary(input_size: tuple[int, ...] | None = None) -> RichText`: Run an optional forward shape trace on `(1, *input_size)` (preserving `.training` state) and return a [`RichText`](core.md#richtext) object that renders an HTML table in Jupyter/Colab and an ASCII summary under `print()`.
- `save_checkpoint(path: str | Path, extra: dict[str, Any] | None = None) -> Path`: Atomically save `model_class`, `model_config`, `model_state_dict`, and `extra`.
- `load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> MadGanModule` *(classmethod)*: Polymorphically inspect `model_class` and reconstruct any concrete `MadGanModule` from `model_config` + `model_state_dict` (`strict=True`). Forces `pretrained=False` during reconstruction so pretrained network weights are never downloaded unnecessarily when loading a fine-tuned checkpoint.
- `default_fit_config() -> dict[str, Any]`: Returns `{"max_epochs": 40, "eval_every_epochs": 1}` by default.
- `configure_optimizers() -> Any`: Returns `torch.optim.AdamW(trainable_params, lr=1e-3)` by default (override for custom optimizer setups or multiple optimizers as a `dict` or `(opts, scheds)` tuple).
- `configure_metrics() -> dict[str, Metric]`: Returns stateful validation metrics attached during `.fit()` and `.evaluate()`.
- `training_step(batch: Any, state: Any) -> StepOutput`: Abstract hook implemented by subclasses.
- `validation_step(batch: Any, state: Any) -> StepOutput`: Abstract hook implemented by subclasses.
- `fit(data, *, max_epochs=None, max_steps=None, eval_every_epochs=None, eval_every_steps=None, optimizer=None, loss=None, scheduler=None, callbacks=None, run_dir=None, device="auto", **trainer_kwargs) -> RunResult`: Instantiate `Trainer` and run training. **In-memory when `run_dir=None`** (writes nothing to disk).
- `evaluate(data, split="val", *, allow_test=False, device="auto", **trainer_kwargs) -> dict[str, Any]`: Evaluate on `"val"` (or `"test"` only when `allow_test=True`) and compute metrics + `inference_ms_per_img`.

---

### `BaseAutoencoder`

```python
class BaseAutoencoder(MadGanModule, ABC)
```

Abstract capability base shared by `ConvAE` and future generative autoencoders (`ConvVAE`, `VAEGAN`).

**Default Fit Config:** `{"max_epochs": 40, "eval_every_epochs": 1}`

**Abstract & Concrete Methods**
- `encode(x: torch.Tensor) -> LatentOutput`: Map `[B, 3, H, W]` into `LatentOutput(z=..., mu=..., logvar=...)`.
- `decode(z: torch.Tensor) -> torch.Tensor`: Map `[B, latent_dim]` back into `[B, 3, H, W]` in `[0, 1]`.
- `extract_features(x: torch.Tensor) -> torch.Tensor`: Return deterministic latent vectors for downstream probes and analysis (`z` for deterministic AE, `mu` for stochastic VAE).
- `forward(x: torch.Tensor) -> LatentOutput`: Encode `x`, decode `enc_out.z`, and populate `LatentOutput(z, mu, logvar, x_recon)`.
- `preview_reconstructions(data, *, split="val", allow_test=False, seed=None, class_names=None, device="auto", figsize=None, save_path=None, show=True) -> Any`: Compare 10 clean class images against reconstructions.

---

### `BaseClassifier`

```python
class BaseClassifier(MadGanModule)
```

Base class for both image classifiers and latent-space probes implementing `training_step`, `validation_step` (with `CrossEntropyLoss`), and `ClassificationMetrics`.

**Default Fit Config:** `{"max_steps": 4000, "eval_every_steps": 100}`

**Methods**
- `configure_optimizers() -> torch.optim.Optimizer`: `AdamW(trainable_params, lr=1e-3, weight_decay=1e-4)`.
- `configure_metrics() -> dict[str, Metric]`: `{"classification": ClassificationMetrics(num_classes=self.num_classes)}`.
- `predict_proba(x_or_loader: torch.Tensor | np.ndarray | Any, device: str | torch.device | None = None) -> torch.Tensor`: Run inference in `eval()` + `torch.no_grad()` (restoring prior `.training` state) and return CPU softmax probabilities `(N, num_classes)`.
- `predict(x_or_loader: torch.Tensor | np.ndarray | Any, device: str | torch.device | None = None) -> torch.Tensor`: Return predicted integer class indices `(N,)`.

---

## Building Blocks

### `ConvDownBlock` & `ConvUpBlock`

```python
class ConvDownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, negative_slope: float = 0.2) -> None

class ConvUpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None
```

- `ConvDownBlock`: `Conv2d(4x4, stride=2, padding=1, bias=False) -> BatchNorm2d -> LeakyReLU(negative_slope, inplace=True)`. Halves spatial dimensions: `(N, C_in, H, W) -> (N, C_out, H//2, W//2)`.
- `ConvUpBlock`: `ConvTranspose2d(4x4, stride=2, padding=1, bias=False) -> BatchNorm2d -> ReLU(inplace=True)`. Doubles spatial dimensions: `(N, C_in, H, W) -> (N, C_out, 2*H, 2*W)`.

---

### `ConvEncoder`

```python
class ConvEncoder(MadGanBlock):
    def __init__(
        self,
        in_channels: int = 3,
        channels: tuple[int, ...] = (32, 64, 128, 256),
        image_size: int = 64,
        negative_slope: float = 0.2,
    ) -> None
```

Shared convolutional encoder backbone reused across autoencoders and Milestone 1 classifiers.

**Shape**
- `forward_features(x)`: `(N, in_channels, image_size, image_size)` → `(N, channels[-1], image_size / 2**k, image_size / 2**k)` (default: `(N, 3, 64, 64)` → `(N, 256, 4, 4)`).
- `forward(x)`: `(N, in_channels, image_size, image_size)` → `(N, out_dim)` (default: `(N, 4096)`).

**Attributes**
- **out_channels** (`int`): Final feature-map channel count (`256` by default).
- **out_shape** (`tuple[int, int, int]`): `(out_channels, spatial, spatial)` = `(256, 4, 4)`.
- **out_dim** (`int`): Flattened feature vector dimension (`4096` by default).

---

### `ConvDecoder`

```python
class ConvDecoder(MadGanBlock):
    def __init__(
        self,
        latent_dim: int = 128,
        channels: tuple[int, ...] = (256, 128, 64, 32),
        out_channels: int = 3,
        image_size: int = 64,
    ) -> None
```

Projects latent vector `z` through `Linear -> Unflatten -> BatchNorm2d -> ReLU`, applies `ConvUpBlock` stages across `channels`, and finishes with `ConvTranspose2d(4x4, s=2, p=1) -> Sigmoid()`.

**Shape**
- Input: `(N, latent_dim)`
- Output: `(N, out_channels, image_size, image_size)` bounded in `[0.0, 1.0]`.

---

## Autoencoders

### `ConvAE`

```python
class ConvAE(BaseAutoencoder):
    def __init__(
        self,
        encoder: ConvEncoder,
        decoder: ConvDecoder,
        latent_dim: int = 128,
        noise_std: float = 0.0,
    ) -> None
```

Registered as `"conv_ae"`. Wires a `ConvEncoder`, linear bottleneck `fc_z = nn.Linear(encoder.out_dim, latent_dim)`, and `ConvDecoder`.

**Shape**
- Input: `(N, 3, 64, 64)` in `[0, 1]`
- `forward(x)`: `LatentOutput(z=(N, latent_dim), x_recon=(N, 3, 64, 64))`

**Behavior & Parameters**
- When `noise_std > 0.0`, `training_step()` corrupts inputs via `add_gaussian_noise(x_clean, noise_std)` before reconstruction against clean `x_clean`. Validation (`validation_step`) always evaluates on clean uncorrupted images.
- Default `d=128` architecture contains **2,429,955** parameters (`encoder`: 690,624; `fc_z`: 524,416; `decoder`: 1,214,915).
- `configure_metrics()` attaches `ReconstructionMSEMetric(key="val_mse")` and `ActiveUnitsMetric(var_threshold=0.01)`.

**Examples**
```python
import madgan as mg

enc = mg.ConvEncoder(channels=(32, 64, 128, 256))
dec = mg.ConvDecoder(latent_dim=128, channels=(256, 128, 64, 32))
ae = mg.ConvAE(encoder=enc, decoder=dec, latent_dim=128, noise_std=0.15)
ae.summary(input_size=(3, 64, 64))

out = ae(torch.rand(4, 3, 64, 64))  # out.z: (4, 128), out.x_recon: (4, 3, 64, 64)
```

### `ConvVAE`

```python
class ConvVAE(BaseAutoencoder):
    def __init__(
        self,
        encoder: ConvEncoder,
        decoder: ConvDecoder,
        latent_dim: int = 128,
        beta: float = 1.0,
        kl_warmup_epochs: int = 0,
        recon_type: str = "mse",
        logvar_clamp: tuple[float, float] = (-10.0, 10.0),
    ) -> None
```

Registered as `"conv_vae"`. Wires a shared `ConvEncoder` into parallel linear heads `fc_mu` and `fc_logvar` of size `(encoder.out_dim, latent_dim)` and decodes via `ConvDecoder`.

**Shape & Probabilistic Contract**
- Input: `(N, 3, 64, 64)` in `[0, 1]`.
- `encode(x)`: Clamps `logvar` to `logvar_clamp` (`(-10.0, 10.0)`), samples `z = mu + exp(0.5 * logvar) * eps` during `model.train()` via `reparameterize(mu, logvar)`, and returns deterministic `z = mu` during `model.eval()`. Returns `LatentOutput(z=z, mu=mu, logvar=logvar)`.
- `extract_features(x)`: Always returns deterministic posterior mean `mu` `(N, latent_dim)` for frozen latent probes and Milestone 1 latent-space analysis.
- `sample(num_samples: int, device: str | torch.device | None = None) -> torch.Tensor`: Samples `z ~ N(0, I)` in `eval()` mode (restoring prior training mode afterward) and decodes `(num_samples, 3, 64, 64)` images in `[0, 1]`.
- `effective_beta(epoch: int | None = None) -> float`: Returns linearly warmed-up `beta * min(1.0, max(1, epoch) / kl_warmup_epochs)` when `kl_warmup_epochs > 0` and `epoch` is provided; otherwise returns `beta`.
- `training_step()` / `validation_step()`: Optimizes `VAELoss` at the current warmed-up `effective_beta` (`train_loss`, `train_recon_loss`, `train_kl`, `effective_beta`), while `validation_step()` evaluates clean VAL at `beta = 1.0` (`val_loss = neg_elbo_beta1`) for fair cross-`beta` comparison.
- `configure_metrics()`: Attaches `ReconstructionMSEMetric(key="val_mse")`, `VAEELBOMetric(recon_type=self.recon_type)` (`val_recon_loss`, `val_kl`, `val_neg_elbo_beta1`), and `ActiveUnitsMetric(var_threshold=0.01)` (tracking posterior means `mu`).

**Examples**
```python
import madgan as mg

enc = mg.ConvEncoder(channels=(32, 64, 128, 256))
dec = mg.ConvDecoder(latent_dim=128, channels=(256, 128, 64, 32))
vae = mg.ConvVAE(encoder=enc, decoder=dec, latent_dim=128, beta=1.0, kl_warmup_epochs=10)
vae.summary(input_size=(3, 64, 64))

prior_imgs = vae.sample(16, device="cpu")  # (16, 3, 64, 64)
```

### Autoencoder Helpers

| Function | Signature | Description |
|---|---|---|
| `add_gaussian_noise` | `(x: torch.Tensor, noise_std: float = 0.15) -> torch.Tensor` | Adds `N(0, noise_std^2)` noise and clamps to `[0.0, 1.0]` (no-op if `noise_std <= 0`). |
| `count_parameters` | `(model: nn.Module) -> int` | Returns `sum(p.numel() for p in model.parameters() if p.requires_grad)`. |

---

## Classification Heads

Registered in `HEADS` (`"gap"`, `"flatten"`, `"latent"`):

### `GAPHead`

```python
class GAPHead(MadGanBlock):
    def __init__(self, in_channels: int = 256, num_classes: int = 10, dropout: float = 0.2) -> None
```

Registered as `"gap"` (`expects_spatial = True`). `AdaptiveAvgPool2d(1) -> Flatten -> Dropout -> Linear`.  
**Shape:** `(N, in_channels, H', W')` → `(N, num_classes)`.

### `FlattenHead`

```python
class FlattenHead(MadGanBlock):
    def __init__(self, in_dim: int = 4096, num_classes: int = 10, dropout: float = 0.2) -> None
```

Registered as `"flatten"` (`expects_spatial = False`). `Dropout -> Linear`.  
**Shape:** `(N, in_dim)` → `(N, num_classes)`.

### `LatentHead`

```python
class LatentHead(MadGanBlock):
    def __init__(
        self,
        in_dim: int = 4096,
        latent_dim: int = 128,
        num_classes: int = 10,
        dropout: float = 0.2,
        latent_activation: bool = False,
    ) -> None
```

Registered as `"latent"` (`expects_spatial = False`). Defines `self.fc_z = nn.Linear(in_dim, latent_dim)` followed by optional `ReLU`, `Dropout`, and linear classification layer—allowing fine-tuning directly from AE `encoder.*` + `fc_z.*` (or future VAE `fc_mu.*`) bottleneck weights.  
**Shape:** `(N, in_dim)` → `(N, num_classes)`.

---

## Image Classifiers

### `EncoderClassifier`

```python
class EncoderClassifier(BaseClassifier):
    def __init__(
        self,
        encoder: ConvEncoder,
        num_classes: int = 10,
        head_type: str = "gap",
        head: nn.Module | None = None,
        dropout: float = 0.2,
        latent_dim: int | None = None,
        latent_activation: bool = False,
        freeze_encoder: bool = False,
        share_encoder: bool = False,
    ) -> None
```

Registered as `"encoder_classifier"`. Powers both **Fine-Tuned AE/VAE Encoder** and **Random-Init Supervised Baseline** runs.

**Shape**
- Input: `(N, 3, H, W)`
- Output logits: `(N, num_classes)`

**Parameters & Safety Semantics**
- **encoder** (`ConvEncoder`): Backbone module. Deep-copied by default (`share_encoder=False`) so downstream fine-tuning never mutates the source autoencoder! If copied with `freeze_encoder=False`, parameters are explicitly unfrozen even if the source was frozen.
- **head_type** (`"gap" | "flatten" | "latent"`, default=`"gap"`): Built-in head selection (ignored when custom `head=` is provided). `head_type="latent"` requires `latent_dim`.
- **head** (`nn.Module | None`, default=`None`): Optional custom PyTorch/MadGanBlock classification head.

**Attributes & Methods**
- **fc_z** (`nn.Linear | None`, *property*): Exposes `LatentHead.fc_z` when `head_type == "latent"`.
- **is_encoder_frozen** (`bool`, *property*): `True` when no encoder parameters have `requires_grad=True`.
- `freeze_encoder() -> None` / `unfreeze_encoder() -> None`: Toggle `requires_grad` on all `self.encoder` parameters.
- `load_encoder_from(source: BaseAutoencoder | str | Path) -> None`: Copy `encoder.*` (and `fc_z.*` / `fc_mu.*` when using `LatentHead`) weights from an in-memory AE/VAE or `.pt` checkpoint (`load_encoder_from_checkpoint` is an alias). Also strips `"vae."` prefixes automatically.
- `parameter_groups(base_lr: float, backbone_lr_scale: float = 1.0) -> list[dict]`: Build optimizer param groups scaling frozen-omitted encoder LR by `backbone_lr_scale` relative to `base_lr`.

**Examples**
```python
ae = mg.MadGanModule.load_checkpoint("results/artifacts/m1_ae_d512/best.pt")

# Fine-tuned classifier with lower LR on the pretrained encoder body
clf = mg.EncoderClassifier(ae.encoder, head_type="gap", freeze_encoder=False)
param_groups = clf.parameter_groups(base_lr=1e-3, backbone_lr_scale=0.3)
```

---

### `ResNet18Classifier`

```python
class ResNet18Classifier(BaseClassifier):
    def __init__(
        self,
        stem_mode: str = "standard",
        dropout: float = 0.2,
        num_classes: int = 10,
        pretrained: bool = True,
    ) -> None
```

Registered as `"resnet18"`. Upper-bound **pretrained reference** model backed by `torchvision.models.resnet18` with registered ImageNet normalization buffers (`im_mean`, `im_std`) applied inside `forward(x)`.

**Parameters**
- **stem_mode** (`"standard" | "small_64"`, default=`"standard"`): `"standard"` uses torchvision's `7x7, s=2` stem + `maxpool`; `"small_64"` swaps in a `3x3, s=1, p=1` conv + `Identity()` maxpool suited for 64x64 inputs.
- **pretrained** (`bool`, default=`True`): Load ImageNet-1k weights (marked `is_ceiling = True` in M1 evaluation—compare on TEST only as an upper reference, never as a representation-learning competitor).

**Methods**
- `parameter_groups(base_lr: float, backbone_lr_scale: float = 1.0) -> list[dict]`: Supports differential backbone vs. `fc` head learning rates.

---

## Frozen Latent Probes

### `LinearProbe` & `MLPProbe`

```python
class LinearProbe(BaseClassifier):
    input_modality = "latent"
    def __init__(self, latent_dim: int, num_classes: int = 10) -> None

class MLPProbe(BaseClassifier):
    input_modality = "latent"
    def __init__(self, latent_dim: int, hidden_dim: int = 256, dropout: float = 0.2, num_classes: int = 10) -> None
```

Registered as `"linear_probe"` and `"mlp_probe"`. Operate directly on 2D latent vectors `(N, latent_dim)` → `(N, num_classes)`.

### `StandardizedProbe`

```python
class StandardizedProbe(BaseClassifier):
    input_modality = "latent"
    def __init__(
        self,
        probe: BaseClassifier,
        mean: list[float] | np.ndarray | torch.Tensor,
        std: list[float] | np.ndarray | torch.Tensor,
    ) -> None
```

Self-contained probe wrapping a `LinearProbe` or `MLPProbe` together with registered `mean` and `std` buffers fitted strictly on `TRAIN` (`StandardizedProbe.from_scaler(probe, scaler)`). Because buffers save inside `model_state_dict`, saved probe checkpoints evaluate raw latent vectors consistently without external scaler files.

---

## Factory & Registry

```python
build_model(model_cfg: dict[str, Any]) -> nn.Module
build_probe(model_type: str, latent_dim: int, hidden_dim: int = 256, dropout: float = 0.2, num_classes: int = 10) -> BaseClassifier
```

`build_model(model_cfg)` dispatches `model_cfg["type"]` against `MODELS` (`['conv_ae', 'conv_vae', 'encoder_classifier', 'linear_probe', 'mlp_probe', 'resnet18']`), forwarding remaining config keys as keyword arguments. For `"encoder_classifier"`, if `pretrained_ae_checkpoint` is set, it automatically loads encoder (and matching bottleneck `fc_z` / `fc_mu` / `vae.fc_mu`) weights from that checkpoint.
