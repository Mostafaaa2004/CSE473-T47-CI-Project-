# CSE473 Computational Intelligence Project (Team T47)

Convolutional Autoencoder and Downstream Classification on a 10-class
64x64 RGB subset of ImageNet-1k (PyTorch, Google Colab + Drive + GitHub).

## Quick Links (GitHub, Drive & One-Click Colab)

- **GitHub Repo (code):** https://github.com/Mostafaaa2004/CSE473-T47-CI-Project-
- **Shared Google Drive (`data/` & `results/`):** https://drive.google.com/drive/folders/1jifb2dXVqpJI1cEsbHBz9zzgqOFl7ReM
- **One-Click Google Colab Notebooks:**
  1. Part A (Autoencoder, Teammate A): https://colab.research.google.com/github/Mostafaaa2004/CSE473-T47-CI-Project-/blob/main/notebooks/01_autoencoder.ipynb
  2. Part B (Probes & Fine-Tuning, Teammate B): https://colab.research.google.com/github/Mostafaaa2004/CSE473-T47-CI-Project-/blob/main/notebooks/02_probes_and_finetune.ipynb
  3. Part B (Baseline & ResNet-18, Teammate C): https://colab.research.google.com/github/Mostafaaa2004/CSE473-T47-CI-Project-/blob/main/notebooks/03_baseline_and_resnet18.ipynb
  4. Final Report & Confusion Matrix: https://colab.research.google.com/github/Mostafaaa2004/CSE473-T47-CI-Project-/blob/main/notebooks/04_final_report.ipynb

## Folder Structure

- `src/` - Reusable Python modules (tracked on GitHub).
- `scripts/` - Runnable CLI scripts such as `build_subset.py` (tracked on GitHub).
- `notebooks/` - Thin Colab notebooks that only import and call `src/` (tracked on GitHub).
- `data/` - Shared Google Drive folder holding `imagenet10_64x64.npz` and split index files.
- `results/` - Shared Google Drive folder holding per-run checkpoints, `history.csv`, and `done.json`.

## Dataset & Preprocessing Rules

- 10 classes (labels 0..9): black swan, malamute, Siberian husky, meerkat,
  warthog, hard disc, jersey, lifeboat, book jacket, gyromitra.
- Image conversion: EXIF transpose -> convert grayscale/CMYK/RGBA/palette to RGB ->
  resize shorter side to 64 preserving aspect ratio (bicubic) -> center-crop 64x64 (`uint8`).
- Splits (`SPLIT_SEED = 47`): TEST = 500 official ILSVRC-2012 val images (50/class);
  VAL = 10% stratified from train folders; TRAIN = remaining 90%; TRAIN 10% = one fixed
  stratified 10% slice of TRAIN.
- If an offensive/corrupt image is deleted, add its filename to `EXCLUDED_FILENAMES`
  in `src/config.py` and re-run `scripts/build_subset.py`.

### Build Commands

Local smoke test:
```bash
python3 scripts/build_subset.py --smoke-test
```

Kaggle dataset build (run once by one teammate, then upload `data/` to shared Drive):
```bash
git clone https://github.com/Mostafaaa2004/CSE473-T47-CI-Project-.git /kaggle/working/ci_project
python3 /kaggle/working/ci_project/scripts/build_subset.py --input-root /kaggle/input/imagenet-object-localization-challenge --output-dir /kaggle/working/data
```

## Checkpointing & Resuming Note

- Every training run saves `last.pt` atomically each epoch and writes `done.json` when finished.
- Note: Data loader shuffle order in an interrupted epoch can differ from an uninterrupted
  run after resuming from `last.pt`.

## Assumptions

1. (a) Autoencoder pretraining in the 10% label experiment: We assume the autoencoder trains
   unsupervised (using NO labels) on ALL `TRAIN` images, and the 10% label limit applies only
   to supervised classifier training (probes and fine-tuning).
2. (b) Frozen probes and the "same augmentation" rule: Frozen probes (linear probe and
   1-hidden-layer MLP) train on saved latent vectors encoded once from un-augmented images, so
   image-level augmentation does not apply to them. The "same augmentation" rule is enforced
   across all classifiers trained directly on images (fine-tuned AE, random baseline, ResNet-18).
3. (c) ResNet-18 on 64x64 images: Tested BOTH the standard ImageNet stem (7x7 stride-2 +
   maxpool) and a 64x64 small-stride stem (3x3 stride-1 conv, no maxpool) inside
   ResNet-18's 8 allowed trials (4 trials each), letting VAL select the winning stem.
   Because ResNet-18 saw TRAIN and VAL images during ImageNet pretraining, it is
   compared on TEST ONLY as an upper ceiling, not a fair rival.