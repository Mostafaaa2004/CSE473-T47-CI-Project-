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
