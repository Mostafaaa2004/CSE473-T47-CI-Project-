# Architecture & Protocol Design Decisions (CSE473 Team T47)

This document justifies every architectural hyperparameter, preprocessing constant, and training protocol default configured in `configs/base.yaml`, `configs/m1_*.yaml`, and `src/madgan/`.

---

## 1. Dataset, Preprocessing & Splits (`configs/base.yaml`)

| Setting | Value | Justification |
|---|---|---|
| `image_size` | `64` | Project brief mandates 64×64 RGB inputs (~13,500 images fit under 200 MB compressed `.npz` and load into Colab RAM in ~2s). |
| `resize_method` | Shorter side to `64` (bicubic) + center crop `64×64` | Preserves original aspect ratio without stretching/squishing objects; bicubic interpolation preserves edges better than bilinear/nearest when downsampling full-res ImageNet photos. |
| EXIF orientation | `ImageOps.exif_transpose` | Prevents sideways/upside-down smartphone photos from corrupting spatial orientation statistics. |
| Color mode handling | Convert `L`, `CMYK`, `RGBA`, `P` → `RGB` | ImageNet contains grayscale (`L`) and CMYK JPEGs; uniform 3-channel RGB avoids shape errors in `Conv2d(3, ...)`. |
| Tensor value range | `float32` in `[0.0, 1.0]` | Matches `ConvDecoder` `Sigmoid()` output and Milestone 2 Table 2.3's requirement to compute reconstruction MSE per pixel on images scaled to `[0, 1]`. |
| `split_seed` | `47` | Fixed seed across all teammates guarantees identical stratified `TRAIN` (90%), `VAL` (10%), and fixed `TRAIN 10%` subsets with zero overlap. |
| `ten_percent_seeds` | `[47, 147, 247]` | Three distinct training seeds on the *same* fixed 10% labeled subset let us report `mean ± std` and judge differences against seed variance. |
| Augmentation (`AUGMENTATION_CFG`) | `RandomCrop(64, padding=4, padding_mode="reflect")`, `RandomHorizontalFlip(p=0.5)`, `ColorJitter(0.15, 0.15, 0.15)` | Mild geometric + photometric invariance locked identically across all image classifiers. `padding_mode="reflect"` avoids artificial black borders introduced by zero-padding (`padding=4`) on 64×64 images. |

---

## 2. Convolutional Autoencoder (`src/madgan/models/`)

### 2.1 Encoder Backbone (`ConvDownBlock` & `ConvEncoder`)

- **Channel progression `(32, 64, 128, 256)`:** Four downsampling stages halve `64×64 → 32×32 → 16×16 → 8×8 → 4×4`, leaving a `256 × 4 × 4 = 4,096`-dim spatial feature tensor. This capacity (~2.1M total AE params at `latent_dim=128`) is expressive enough for 10 ImageNet classes without overfitting ~11,700 unlabeled `TRAIN` images and trains comfortably within free Colab T4 memory/time budgets.
- **`kernel_size=4, stride=2, padding=1`:** With an even input size ($H=64$), a `4×4` kernel with `stride=2, padding=1` produces an exact integer halving ($H_{\text{out}} = \lfloor (H + 2(1) - 4)/2 \rfloor + 1 = H/2$) with symmetric receptive field coverage (unlike `3×3` stride-2, which shifts coverage by 1 pixel on even grids) and mirrors the decoder's `ConvTranspose2d(k=4, s=2, p=1)`.
- **`bias=False` before `BatchNorm2d`:** `BatchNorm2d` already learns a per-channel affine shift $\beta$, making any preceding convolutional bias redundant.
- **`BatchNorm2d`:** Stabilizes activation scales across layers, accelerates convergence under Adam, and prepares the backbone for adversarial training in Milestone 2 (VAE-GAN).
- **`LeakyReLU(negative_slope=0.2)`:** Prevents "dying ReLU" units when negative pre-activations dominate early training, preserves gradient flow for negative activations entering the unconstrained linear bottleneck, and follows standard DCGAN / VAE-GAN encoder design.
- **Backbone / Bottleneck Separation:** `ConvEncoder` stops at the spatial feature map (`[B, 256, 4, 4]` via `forward_features(x)`, or `[B, 4096]` via `forward(x)`). The bottleneck projection (`fc_z` in `ConvAE`, or future `fc_mu` + `fc_logvar` in `ConvVAE`) lives in the `BaseAutoencoder` subclass. This lets the exact same encoder backbone be reused across `ConvAE`, `ConvVAE`, `EncoderClassifier`, and Milestone 2's VAE-GAN without copy-pasting.

### 2.2 Decoder (`ConvUpBlock` & `ConvDecoder`)

- **`Linear(latent_dim, 4096, bias=False) -> Unflatten(1, (256, 4, 4)) -> BatchNorm2d(256) -> ReLU`:**
  - Applying `BatchNorm2d(256)` *after* `Unflatten` rather than `BatchNorm1d(4096)` before `Unflatten` reduces normalization parameters from $2 \times 4{,}096 = 8{,}192$ down to $2 \times 256 = 512$ (**16× fewer parameters**), while `bias=False` on `Linear` removes another 4,096 redundant bias weights absorbed by `BatchNorm2d`.
- **`ConvTranspose2d(kernel_size=4, stride=2, padding=1)`:** Because `kernel_size=4` is evenly divisible by `stride=2`, every output pixel receives equal overlap from input pixels, avoiding checkerboard artifacts common with `kernel_size=3, stride=2`.
- **`ReLU` in decoder hidden blocks:** Standard asymmetric pairing with `LeakyReLU(0.2)` in the encoder (matches DCGAN generator conventions).
- **Final `ConvTranspose2d(32, 3, k=4, s=2, p=1, bias=True) -> Sigmoid()`:** Outputs valid RGB intensities in `[0.0, 1.0]` directly compatible with per-pixel `MSE` loss. `bias=True` is retained on the final layer because there is no `BatchNorm2d` after it.

### 2.3 Autoencoder Sweep & Losses (`src/madgan/losses/reconstruction.py`)

- **Per-pixel MSE (`MSELoss(reduction="mean")`) on `[0, 1]`:** Corresponds to a factorized Gaussian likelihood $\mathcal{N}(\hat{x}, \sigma^2 I)$ with constant $\sigma^2$, keeps loss magnitude invariant to batch size and image resolution, and aligns directly with Table 2.3's per-pixel MSE metric.
- **Latent dimensions `{32, 128, 512}`:** Tests under-complete (`32`, ~384× compression from 12,288 values), balanced (`128`, 96× compression), and high-capacity (`512`, 24× compression) bottlenecks under identical optimizer (`Adam`, `lr=1e-3`), batch size (`128`), and epoch budget (`40`).
- **Denoising `noise_std=0.15`:** Corrupts clean `[0, 1]` inputs with $\mathcal{N}(0, 0.15^2)$ clamped to `[0, 1]` during training (target remains clean `x`) to discourage identity memorization; all runs are evaluated on **clean** `VAL` images for fair comparison.
- **Active latent unit threshold (`var > 0.01`):** Matches the project brief specification (p. 3): a latent dimension $i$ is active iff $\operatorname{Var}_{x \in \text{VAL}}(z_i(x)) > 0.01$.
- **Configurable AE winner selection (`selection_metric`):** `val_mse` is supported alongside `val_probe_macro_f1` and `manual_run_id` because `d=512` can trivially achieve the lowest raw pixel MSE due to wider bottleneck capacity without necessarily producing the best semantic representation.

### 2.4 Variational Autoencoder (`ConvVAE`, `VAELoss` & KL Warm-Up)

- **Dual bottleneck (`fc_mu`, `fc_logvar`) with `logvar_clamp=(-10.0, 10.0)`:** Reuses the identical `ConvEncoder` / `ConvDecoder` backbone while projecting `encoder.out_dim` into Gaussian posterior parameters `(mu, logvar)`. Clamping `logvar` avoids `exp(0.5 * logvar)` overflow early in training and stabilizes reparameterization (`z = mu + exp(0.5 * logvar) * eps` in `train()`, deterministic `mu` in `eval()` and `extract_features()`).
- **Consistent per-image ELBO scaling (`F.mse_loss(..., reduction="sum") / batch_n` + closed-form KL):** Summing squared error per image (rather than averaging over $3 \times 64 \times 64 = 12{,}288$ coordinates) puts reconstruction loss on the exact same per-image scale as the $d$-dimensional closed-form KL divergence $\sum_{j=1}^d D_{\text{KL}}(q(z_j|x)\,\|\,\mathcal{N}(0, 1))$, preventing posterior collapse that occurs when element-averaged MSE (~0.01) is paired with unscaled summed KL (~100).
- **Fixed $\beta = 1.0$ validation ELBO (`val_neg_elbo_beta1`) for fair selection:** Training may optimize any $\beta$ (`0.25`, `1.0`, `4.0`) or linear warm-up schedule (`KLWarmupCallback`), while validation (`VAEELBOMetric` and `validation_step`) always reports the standard $\beta = 1.0$ negative ELBO alongside raw `val_mse` and `val_kl` so runs across different $\beta$ settings remain directly comparable.
- **Linear KL warm-up (`KLWarmupCallback`, priority `15`):** Ramps effective $\beta$ linearly from `1 / warmup_epochs` to `target_beta` across the opening epochs (`on_epoch_begin`) and persists `current_beta` via `state_dict()` / `load_state_dict()` for deterministic crash/resume parity.
- **One-factor-at-a-time VAE sweep (`configs/sweeps/m1_vae_sweep.yaml`):** 6 canonical configs sweep `latent_dim` (`32`, `128`, `512` at $\beta=1.0$ with `kl_warmup_epochs=10`), KL weight ($\beta \in \{0.25, 4.0\}$ at `d=128` with warm-up), and warm-up ablation (`kl_warmup_epochs=0` vs. `10` at `d=128, beta=1.0`).

---

## 3. Downstream Classifiers & Probes (`src/madgan/models/classifiers.py`, `src/madgan/models/probes.py`)

- **Frozen Probes (`LinearProbe`, `MLPProbe`, `StandardizedProbe`):**
  - Extract deterministic representations via `ae.extract_features(x)` (`z` for `ConvAE`, `mu` for `ConvVAE`) on **un-augmented** images once, fit `LatentScaler` strictly on **TRAIN** `(mean, std)` to prevent VAL/TEST leakage, and embed those stats as persistent buffers in `StandardizedProbe` so checkpoints remain portable without external `.npz` files.
  - `MLPProbe` uses 1 hidden layer (`Linear -> ReLU -> Dropout -> Linear`) per the project brief (p. 3).
- **DRY Configurable `EncoderClassifier` (`head_type: "gap" | "flatten" | "latent"`, `freeze_encoder: false`):**
  - Deep-copies `encoder` by default (`share_encoder=False`) so downstream fine-tuning never mutates a shared pretrained AE encoder.
  - **`gap` (default):** `AdaptiveAvgPool2d(1) -> Flatten -> Dropout(p) -> Linear(256, 10)` on `encoder.forward_features(x)` (`[B, 256, 4, 4]`). Adds only **2,570 head parameters**, prevents spatial overfitting at 10% labels (~1,170 images), avoids applying a destructive `ReLU` to unconstrained `z` (which zeroes ~50% of pretrained bottleneck features at step 0), and decouples the Random-Init Baseline from Part A's `latent_dim`.
  - **`flatten`:** `Dropout(p) -> Linear(4096, 10)` on `encoder(x)` (`[B, 4096]`), supporting direct ablation against `gap` via a single YAML line.
  - **`latent`:** `fc_z(4096 -> latent_dim) -> [optional ReLU] -> Dropout(p) -> Linear(latent_dim, 10)` (with `latent_activation: false` by default so unconstrained `z` is preserved), enabling controlled comparison with bottleneck-coupled fine-tuning.
- **`ResNet18Classifier` (Pretrained Ceiling):**
  - Supports both `standard` (`7×7` stride-2 + maxpool) and `small_64` (`3×3` stride-1 conv, no maxpool) stems within the 8-trial budget, plus internal ImageNet `(mean, std)` normalization so the `DataLoader` remains identical (`[0, 1]`) across all models. Treated strictly as a TEST-only upper reference (not a fair competitor).

---

## 4. Training & Evaluation Protocol (`configs/base.yaml`)

- **`max_classifier_steps=4000`:** Ensures every image classifier receives the exact same maximum gradient update budget regardless of whether `TRAIN` has 11,700 images (100%) or 1,170 images (10%).
- **`eval_every_steps=100`, `early_stopping_patience_evals=7`, `min_delta=1e-4`:** Evaluating and ticking early stopping on **fixed step intervals** (every 100 steps; 700-step patience window) rather than epochs ensures identical stopping behavior at 100% (~92 steps/epoch) and 10% (~10 steps/epoch) labels.
- **`max_trials_per_model=8` & zero TEST leakage:** Trial configs are capped at `<= 8` (unless `enforce_trial_cap=False` is explicitly passed for custom studies) and validated by `src/madgan/core/config.py`. Tuning and reporting (`src/madgan/experiments/report.py`) select winners strictly by `val_macro_f1` (tie-breaking on `-val_loss`); `TEST` is evaluated **once** on the final selected checkpoint via `src/madgan/experiments/evaluate.py` (`madgan eval`).
- **Pairwise 10%-label verdict rule:** A difference between two models at 10% labels is treated as real only when $|\mu_A - \mu_B| > \max(\sigma_A, \sigma_B)$ across the 3 seeds (`[47, 147, 247]`).
