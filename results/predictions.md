# Pre-Registered Study Predictions (CSE473 Team T47)

> Commit your expectation and reasoning **before** launching each main study (Fall 26 Project Brief, p. 7). A wrong prediction is completely fine and will be discussed alongside the results.

---

## Milestone 1 — Study 1: Autoencoder Bottleneck & Denoising Sweep

- **Author:** Mohammed
- **Date (UTC):** 2026-12-04
- **Configs:** `configs/sweeps/m1_ae_sweep.yaml` (`d=128`, `d=32`, `d=512`, `d=128 denoising`)
- **Prediction:**
  - **Best overall / lowest clean VAL reconstruction MSE:** `m1_ae_d512` (`latent_dim=512`, `noise_std=0.0`) — the largest latent vector without input noise will retain the most information and perform best.
  - _Which run do you expect to yield the most linearly separable latent representation (`z`) for downstream probes, and why?_
  the run with the smallest latent vector (`d=32`) because the network cannot carve complex curves and must use these few dimensions carefully
  - _Which classes do you expect to overlap in 2D latent space (t-SNE/UMAP)?_
  the husky and the wolf

---

## Milestone 1 — Study 2: Classification & Label Efficiency (100% vs. 10% Labels)

- **Author:** _TBD_
- **Date (UTC):** _YYYY-MM-DD_
- **Configs:** `configs/m1_probe_linear.yaml`, `configs/m1_probe_mlp.yaml`, `configs/m1_cls_finetune.yaml`, `configs/m1_cls_baseline.yaml`, `configs/m1_cls_resnet18.yaml`
- **Prediction:**
  - _How will the frozen linear probe, frozen MLP probe, fine-tuned encoder, and random-init supervised baseline rank at 100% labels vs. 10% labels?_
  - _Where will unsupervised AE pretraining help most (beyond 1-seed noise under the `|mean_a - mean_b| > max(std_a, std_b)` rule)?_
  - _Which pair of classes will be most confused on TEST?_

### Pretrained Reference Sub-Study (ImageNet-1k ResNet-18 Ceiling on 64×64)

- **Author:** `jessicasamy`
- **Date (UTC):** `2026-12-03`
- **Config:** `configs/m1_cls_resnet18.yaml` (8 trials at 100% labels: 4 `standard` stem + 4 `small_64` stem, native `64×64` RGB input)
- **Prediction:**
  - **VAL vs. TEST gap (optimistic VAL):** Because `torchvision` ResNet-18 was pretrained on all ILSVRC-2012 training images (which include our `TRAIN` and `VAL` splits), `VAL` Top-1 accuracy and Macro-F1 will be optimistically high (~88–95%+) and visibly higher than `TEST` (which uses the official ILSVRC-2012 validation images unseen during pretraining). On `TEST`, ResNet-18 should still act as a strong upper reference (~80–90% Top-1 / Macro-F1), well above from-scratch and AE-pretrained models.
  - **`standard` vs. `small_64` stem on 64×64:** The `standard` stem (`7×7` stride-2 conv + maxpool) aggressively downsamples `64×64` to `2×2` before global average pooling, but retains all pretrained `conv1` filters. The `small_64` stem (`3×3` stride-1 conv, no maxpool) preserves `8×8` spatial resolution, but introduces a randomly initialized `conv1` that must align with pretrained downstream blocks within 4,000 steps. We expect `small_64` (with unscaled LR on its fresh `conv1`) to slightly edge out or match `standard` on `VAL` Macro-F1 if it adapts quickly, while `standard` with a conservative `backbone_lr_scale` (`0.1`–`0.3`) will converge faster and more stably.
  - **Most confused class pair on TEST:** `malamute` (label `1`) vs. `Siberian husky` (label `2`) will dominate the off-diagonal confusion matrix errors, since both are closely related Arctic sled-dog breeds whose subtle facial and coat differences degrade at `64×64` resolution.
